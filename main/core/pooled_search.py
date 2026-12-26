"""Search several collections as if they were one index.

Each collection finds its own candidates; from there the hits share one order,
one pass through the cross-encoder and one title-boost scale. See
docs/search-invariants.md, number 6, for what this rests on.
"""
import logging
import time

import numpy as np

from main.core.documents_collection_searcher import candidate_counts
from main.core.search_policy import score_spread
from main.indexes.indexers.hybrid_search_indexer import RRF_K
from main.utils.performance import delta_ms

logger = logging.getLogger(__name__)

# How many times the passages of one collection a search over several scores.
POOL_FACTOR = 2
# This many hits of each collection are always scored.
FIRST_OF_EACH = 3


def rank_as_one(lists):
    """Rank the hits of several collections with the fusion of ``HybridSearchIndexer``.

    ``lists`` is ``{collection: {"faiss": rows, "bm25": rows}}``, a row being
    ``(chunk_id, place, score)`` with the place in the collection's own list and
    a lower score for a better hit; either list may be missing. Returns
    ``[((collection, chunk_id), fused_score)]``, best first, higher = better.
    The order of ``lists`` never decides a tie: between equal rows of one kind
    the collection's name does, between equal fused scores the place by distance.
    """
    def rows(kind):
        return [((name, chunk_id), place, score)
                for name, found in lists.items() for chunk_id, place, score in found.get(kind, ())]

    by_distance = sorted(rows("faiss"), key=lambda row: (row[2], row[0][0]))
    # By turns: a word weighs differently in each collection, so BM25 scores
    # only decide between hits with the same place.
    by_turns = sorted(rows("bm25"), key=lambda row: (row[1], row[2], row[0][0]))

    fused = {}
    for ranked in (by_distance, by_turns):
        for place, (hit, _, _) in enumerate(ranked):
            fused[hit] = fused.get(hit, 0) + 1.0 / (RRF_K + place)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


def search_as_one(searchers, texts, *, title_boost_query, trace, filtered,
                  max_number_of_chunks, skip_reranker=False, **result_options):
    """Search ``{collection: searcher}``, each with its own ``texts[collection]``.

    ``filtered``: a metadata filter runs on the results afterwards, so every
    collection keeps the hits it would keep in a search alone, and only their
    order is common. No document is cut either: the caller cuts after the filter.
    ``result_options`` go to ``DocumentCollectionSearcher.finish``.

    Returns ``[(collection, response)]`` with the responses of
    ``DocumentCollectionSearcher.search``, whose scores compare across the list.
    """
    t_start = time.monotonic()
    skip_reason = _skip_reason(searchers, texts, skip_reranker)
    scored = skip_reason is None
    if skip_reason:
        trace.set_reranker_skipped(True, reason=skip_reason)

    keep, fetch_k = candidate_counts(max_number_of_chunks, scored)
    found = {name: searcher.fetch_candidates(texts[name], fetch_k, trace, for_pool=True)
             for name, searcher in searchers.items()}
    t_index = time.monotonic()

    everything = rank_as_one({name: candidates.breakdown for name, candidates in found.items()})
    one_pool = scored and not filtered
    if one_pool:
        ranked = _to_score(everything, POOL_FACTOR * fetch_k, found)
    elif filtered:
        handed_on = {hit for name in found for hit in _own_hits(name, found)}
        ranked = [(hit, score) for hit, score in everything if hit in handed_on]
        result_options["max_number_of_documents"] = None
    else:
        ranked = everything[:fetch_k]
    _record_places("rrf", everything, found, only=dict(ranked))
    rank_ms = delta_ms(t_index, time.monotonic())

    rerank_ms = scored_count = 0
    if scored and ranked:
        pairs = _pairs(ranked, searchers, texts, found)
        t_pairs = time.monotonic()
        scores = next(iter(searchers.values())).reranker.score(pairs)
        rerank_ms, scored_count = delta_ms(t_pairs, time.monotonic()), len(pairs)
        scored_hits = [hit for hit, _ in ranked]
        ranked = sorted(((hit, float(score)) for hit, score in zip(scored_hits, scores)),
                        key=lambda item: item[1], reverse=True)
        _record_places("ce", ranked, found)
        if filtered:
            kept = _kept_alone(scored_hits, scores, keep, found)
            ranked = [(hit, score) for hit, score in ranked if hit in kept]

    # Lower = better from here on, as in every searcher.
    # Without a filter every scored hit goes on, but only the first ``keep`` count
    # for the spread. A single hit in all has no spread, and gets no title boost.
    first = ranked if filtered else ranked[:keep]
    score_range = score_spread(-first[0][1], -first[-1][1]) if len(first) > 1 else None
    # The collection with the best hit first: results with equal scores then do
    # not depend on the order the collections were loaded in.
    hits = {}
    for (name, chunk_id), score in ranked:
        hits.setdefault(name, []).append((chunk_id, -score))

    per_collection = []
    for name in (*hits, *(name for name in searchers if name not in hits)):
        own = hits.get(name, [])
        own_ms = sum(found[name].timings.values())
        per_collection.append((name, searchers[name].finish(
            found[name],
            np.array([[score for _, score in own]], dtype=np.float32),
            np.array([[chunk_id for chunk_id, _ in own]], dtype=np.int64),
            scored=scored,
            title_boost_query=title_boost_query,
            score_range=score_range,
            leave_noise=one_pool,
            t_start=time.monotonic() - own_ms / 1000,
            **result_options,
        )))

    trace.record_pool(collections=len(searchers), candidates=len(everything),
                      scored=scored_count, rankMs=rank_ms, rerankMs=rerank_ms)
    logger.info(
        "Search of %d collections: %d candidates, %d scored: index=%dms, rank=%dms, rerank=%dms, total=%dms",
        len(searchers), len(everything), scored_count,
        delta_ms(t_start, t_index), rank_ms, rerank_ms, delta_ms(t_start, time.monotonic()),
    )
    return per_collection


def _to_score(everything, count, found):
    """The first hits of each collection by its own ranking, filled up to ``count`` in the common order.

    Distances favour passages in the language of the query, so the best hits of a
    collection in another language can be far down the common list.
    """
    chosen = {hit for name in found for hit in _own_hits(name, found)[:FIRST_OF_EACH]}
    for hit, _ in everything:
        if len(chosen) >= count:
            break
        chosen.add(hit)
    return [(hit, score) for hit, score in everything if hit in chosen]


def _own_hits(name, found):
    """The hits the collection's own index handed on, in its own order."""
    return [(name, int(chunk_id)) for chunk_id in found[name].indexes[0] if chunk_id >= 0]


def _kept_alone(hits, scores, keep, found):
    """The first ``keep`` hits of each collection by score.

    Sorted as in ``CrossEncoderReranker.rerank``, so that equal scores are cut
    as in a search of that collection alone.
    """
    place = {hit: i for i, hit in enumerate(hits)}
    kept = set()
    for name in found:
        own = _own_hits(name, found)
        if own:
            order = np.argsort(np.asarray(scores)[[place[hit] for hit in own]])[::-1]
            kept.update(own[i] for i in order[:keep])
    return kept


def _skip_reason(searchers, texts, skip_reranker):
    """The first reason to skip scoring, asked once per different text."""
    different = {(texts[name], bool(searcher.reranker)): searcher
                 for name, searcher in searchers.items()}
    for (text, _), searcher in different.items():
        reason = searcher.reranker_skip_reason(text, skip_reranker)
        if reason:
            return reason
    return None


def _pairs(ranked, searchers, texts, found):
    """``(query, passage)`` for each hit, with the query its collection was searched with."""
    ids = {}
    for (name, chunk_id), _ in ranked:
        ids.setdefault(name, []).append(chunk_id)
    passages = {}
    for name, chunk_ids in ids.items():
        t0 = time.monotonic()
        for chunk_id, passage in zip(chunk_ids, searchers[name].get_chunk_texts([chunk_ids])):
            passages[name, chunk_id] = passage
        found[name].timings["chunkLoad"] = delta_ms(t0, time.monotonic())
    return [(texts[name], passages[name, chunk_id]) for (name, chunk_id), _ in ranked]


def _record_places(stage, ranked, found, only=None):
    """Record each hit's place in ``ranked`` on the trace of its collection, or that of ``only`` some."""
    for place, ((name, chunk_id), score) in enumerate(ranked):
        if found[name].trace.enabled and (only is None or (name, chunk_id) in only):
            found[name].trace.record_stage(stage, chunk_id=chunk_id, rank=place, score=score)
