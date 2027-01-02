"""Embedding route: texts in, vectors out."""
import asyncio
import base64
import logging
import traceback
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from main.runtime.knowledge_store import KnowledgeStore, get_store

logger = logging.getLogger(__name__)

MAX_TEXTS = 256
MAX_TEXT_CHARS = 2000


class _NoEchoRoute(APIRoute):
    """Answers a bad body with a 422 that leaves out what the caller sent.

    FastAPI's own 422 repeats the rejected value under ``input``, and names an
    unknown field in ``loc``.
    """

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def no_echo(request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                detail = [
                    {
                        "type": e["type"],
                        "loc": [p for p in e["loc"] if isinstance(p, int) or p in ("body", "texts")],
                        "msg": e["msg"],
                    }
                    for e in exc.errors()
                ]
            raise HTTPException(status_code=422, detail=detail)

        return no_echo


router = APIRouter(route_class=_NoEchoRoute)

# An asyncio lock, so a waiting call holds no worker thread: searches run on the
# same thread pool, and enough waiting calls would otherwise fill it.
_one_call_at_a_time = asyncio.Lock()


class EmbedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: list[Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]] = Field(
        min_length=1, max_length=MAX_TEXTS
    )


def _embed(embedder, texts: list[str]) -> dict:
    vectors = np.asarray(embedder.embed_queries(texts), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not (np.isfinite(norms).all() and norms.all()):
        raise ValueError("the model returned a vector without a direction")
    return {
        "model": embedder.model_name,
        "dimensions": vectors.shape[1],
        "encoding": "f32le-base64",
        "vectors": [base64.b64encode(row.tobytes()).decode("ascii")
                    for row in (vectors / norms).astype("<f4")],
    }


@router.post("/api/embed")
async def embed(req: EmbedRequest, request: Request, store: KnowledgeStore = Depends(get_store)):
    """Turn texts into vectors of length 1, in order, with the loaded search model.

    Every text gets the model's QUERY prefix. The caller compares these vectors
    with each other, and both sides are the same kind of text, so one prefix
    serves all. They are not meant for an index, whose side has the passage prefix.

    One call runs at a time. On a Mac it goes to the GPU in batches, so a search
    waits for a batch and not for the whole call. On a server without a GPU, a
    search shares the processor for the whole call. The texts are never logged.
    """
    embedder = store.shared_embedder
    if embedder is None:
        raise HTTPException(status_code=503, detail="No embedding model is loaded")
    # uvicorn can stop reading the connection after a large body (seen from about
    # 250 KB), and then misses a hang-up. Asking once before the wait makes it read again.
    await request.is_disconnected()
    async with _one_call_at_a_time:
        if await request.is_disconnected():
            # Nobody reads this answer. The model would only hold up the next call and a stop.
            raise HTTPException(status_code=499, detail="The caller has hung up")
        try:
            return await run_in_threadpool(_embed, embedder, req.texts)
        except Exception as exc:
            # No message and no exc_info: a tokenizer error can quote its input.
            logger.error("Embedding %d texts failed: %s\n%s", len(req.texts),
                         type(exc).__name__, "".join(traceback.format_tb(exc.__traceback__)))
    raise HTTPException(status_code=500, detail="Embedding failed")
