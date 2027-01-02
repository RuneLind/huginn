"""POST /api/embed, through the real app with a fake model."""
import asyncio
import base64
import json
import logging
import threading
import time
import types
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from knowledge_api_server import app
from main.indexes.embeddings import sentence_embeder
from main.routes import embed as embed_route
from main.runtime.knowledge_store import get_store

SECRET = "zebra-hemmelig"


def _encode(texts, **_):
    """A vector that is not of length 1 and points a different way for each text length."""
    return np.array([[3.0, float(len(t)), 0.0] for t in texts], dtype=np.float32)


@pytest.fixture
def model(monkeypatch):
    fake = MagicMock()
    fake.device.type = "mps"
    fake.encode.side_effect = _encode
    with patch.object(sentence_embeder, "SentenceTransformer", return_value=fake):
        embedder = sentence_embeder.SentenceEmbedder(
            "any-model", query_prefix="query: ", passage_prefix="passage: ")
    monkeypatch.setattr(embed_route, "_one_call_at_a_time", asyncio.Lock())
    monkeypatch.setitem(app.dependency_overrides, get_store,
                        lambda: types.SimpleNamespace(shared_embedder=embedder))
    return fake


def _post(body):
    return TestClient(app).post("/api/embed", json=body)


def _vectors(response):
    assert response.status_code == 200, response.text
    return np.array([np.frombuffer(base64.b64decode(v), dtype="<f4") for v in response.json()["vectors"]])


def test_answers_one_vector_of_length_1_per_text_in_order(model):
    texts = ["aaaa", "a", "aaaaaaaa", "aa"]

    response = _post({"texts": texts})

    vectors = _vectors(response)
    body = response.json()
    assert {k: body[k] for k in ("model", "dimensions", "encoding")} == {
        "model": "any-model", "dimensions": 3, "encoding": "f32le-base64"}
    expected = _encode(["query: " + t for t in texts])
    np.testing.assert_allclose(vectors, expected / np.linalg.norm(expected, axis=1, keepdims=True), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


def test_every_text_gets_the_query_prefix_and_the_last_batch_is_filled(model):
    _vectors(_post({"texts": ["a", "b"]}))

    encoded = model.encode.call_args.args[0]
    assert encoded[:2] == ["query: a", "query: b"]
    assert encoded[2:] == [""] * (sentence_embeder.PASSAGE_BATCH_SIZE - 2)


@pytest.mark.parametrize("texts", [["a"], ["a"] * 256, ["x" * 2000], ["\U0001F600" * 2000]])
def test_the_limits_themselves_are_accepted(model, texts):
    assert len(_vectors(_post({"texts": texts}))) == len(texts)


@pytest.mark.parametrize("body", [
    {"texts": []},
    {"texts": [SECRET] * 257},
    {"texts": [SECRET, ""]},
    {"texts": [SECRET, SECRET + "x" * 2000]},
    {"texts": ["x" * 2001]},
    {"texts": [SECRET, 7]},
    {"texts": [[SECRET]]},
    {"texts": SECRET},
    {"texts": [SECRET], SECRET: 1},
    {"text": [SECRET]},
    {},
    [SECRET],
    SECRET,
])
def test_any_other_body_is_a_422_that_repeats_no_input(model, body):
    response = _post(body)

    assert response.status_code == 422
    assert SECRET not in response.text
    assert "xxxx" not in response.text
    assert "input" not in response.json()["detail"][0]
    model.encode.assert_not_called()


@pytest.mark.parametrize("content, content_type", [
    (json.dumps({"texts": [SECRET]}), "text/plain"),
    ('{"texts": ["' + SECRET, "application/json"),
    ('{"texts": ["' + SECRET + '\\ud800"]}', "application/json"),
])
def test_a_body_that_is_not_a_json_object_repeats_no_input(model, content, content_type):
    response = TestClient(app).post("/api/embed", content=content, headers={"content-type": content_type})

    assert response.status_code == 422
    assert SECRET not in response.text
    model.encode.assert_not_called()


def test_no_model_loaded_is_a_503():
    with patch.dict(app.dependency_overrides,
                    {get_store: lambda: types.SimpleNamespace(shared_embedder=None)}):
        response = _post({"texts": ["a"]})

    assert response.status_code == 503
    assert response.json() == {"detail": "No embedding model is loaded"}


def test_a_failing_model_logs_and_answers_without_the_text(model, caplog):
    def fail(texts, **_):
        raise ValueError(f"cannot read {texts}")

    model.encode.side_effect = fail
    with caplog.at_level(logging.DEBUG):
        response = _post({"texts": [SECRET]})

    assert response.status_code == 500
    assert response.json() == {"detail": "Embedding failed"}
    assert "ValueError" in caplog.text
    assert "embed_queries" in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.parametrize("value", [0.0, float("nan")])
def test_a_vector_without_a_direction_fails_the_whole_call(model, value):
    model.encode.side_effect = lambda texts, **_: np.array([[1.0, 0.0]] + [[value, 0.0]] * (len(texts) - 1))

    assert _post({"texts": ["a", "b"]}).status_code == 500


def _run(scenario):
    async def main():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await asyncio.wait_for(scenario(client), timeout=20)

    return asyncio.run(main())


def test_two_calls_do_not_run_at_once(model):
    running, overlaps = [], []

    def slow(texts, **_):
        running.append(1)
        overlaps.append(len(running))
        time.sleep(0.05)
        running.pop()
        return _encode(texts)

    model.encode.side_effect = slow

    async def scenario(client):
        return await asyncio.gather(*(client.post("/api/embed", json={"texts": ["a" * n]}) for n in (1, 2, 3)))

    responses = _run(scenario)

    assert overlaps == [1, 1, 1]
    firsts = [_vectors(r)[0][1] for r in responses]
    assert firsts == sorted(firsts) and len(set(firsts)) == 3


def test_waiting_calls_leave_the_worker_threads_to_searches(model):
    """The pool has 40 threads. /health runs on one, as /api/search does."""
    release = threading.Event()
    model.encode.side_effect = lambda texts, **_: release.wait(15) and _encode(texts)

    async def scenario(client):
        calls = [asyncio.create_task(client.post("/api/embed", json={"texts": ["a"]})) for _ in range(60)]
        try:
            await asyncio.sleep(0.3)
            health = await asyncio.wait_for(client.get("/health"), timeout=3)
        finally:
            release.set()
        return health, await asyncio.gather(*calls)

    health, responses = _run(scenario)

    assert health.status_code == 200
    assert {r.status_code for r in responses} == {200}
