"""Per-search trace recorder.

Captures stage-by-stage data (graph expansion, FAISS / BM25 ranks, RRF, cross-encoder,
title boost, confidence filtering, timings) so callers can see *why* a result ranked
where it did.

Designed for zero overhead when disabled: callers either hold a real `SearchTrace` or
a `NullSearchTrace`. Both expose the same surface; the null variant short-circuits
every method to a no-op and returns sibling null collectors so the caller never branches.

What ``to_dict`` gives (camelCase; places count from 0, times are milliseconds):

- ``query``: ``raw`` and ``expanded`` text, ``detectedEntities``,
  ``expansionTerms``, ``graphAnswered``, and ``rerankerSkipped`` with
  ``rerankerSkipReason`` (``no_reranker``, ``caller_opted_out`` or
  ``english_query``). Those two are set when any pass skipped scoring, also when
  only the corrective rescue did.
- ``collections``: one block per collection and pass, so a corrective rescue
  adds a second block for each. See below.
- ``pools``: one entry per pass that ranked several collections as one list, and
  absent when none did. ``collections`` is how many took part, ``candidates``
  how many hits the common list had before it was cut, ``scored`` how many the
  cross-encoder read (0 = not scored; without a metadata filter up to twice as
  many as for one collection, or the first 3 of each when that is more),
  ``rankMs`` and ``rerankMs`` the time.
- ``response``: ``bestScore`` (the best relevance, 0 to 1, higher = better, taken
  before ``min_relevance``), ``noConfidentResults``,
  ``retryHints``, ``droppedByMinRelevance``, ``reranked`` and ``corrective``.
- ``totalMs`` and ``schemaVersion``. New keys do not raise the version.

A block in ``collections`` has ``name``, ``indexer``, ``fetchK`` (how many hits
the index was asked for; a hybrid index reads three times as many from each of
its two lists), ``candidates``, ``confidence`` (``lowConfidence``,
``bestScore``, here the raw score, lower = better, the two thresholds and
``filteredCount``, the documents dropped as noise) and ``timingsMs``
(``indexFetch``, ``chunkLoad``, ``rerank``, ``titleBoost``, ``assembly``,
``total``). After a common pass ``rerank`` is 0: the scoring is shared, and its
time is in ``pools``, not in ``total``.

A candidate is a passage that any stage saw: ``chunkId``, ``documentId`` and
``docTitle`` (set for the hits that got a ``final`` place), and ``stages``.
``headings``, ``kept`` and ``dropReason`` are there for a recorder that sets
them; the search does not, so ``kept`` is always true. A hit without a ``final``
place was cut before the results were built; one with it can still be left out
of the answer (noise, a duplicate, a filter, the limit). Each stage has ``rank`` and
``score``:

- ``faiss``: place and distance in the collection's own FAISS list, lower =
  better. Absent for a FAISS-only collection searched alone.
- ``bm25``: place and negated BM25 score in the collection's own list, lower =
  better.
- ``rrf``: fused score, higher = better. After a common pass the place is the one
  in the common list, and only the hits that were kept have it. The first 3 of
  each collection are scored wherever they are, and with a metadata filter each
  collection keeps its own, so places can be far behind the others.
- ``ce``: the cross-encoder's score, higher = better, for every hit it read. After
  a common pass the place is the one in the common list.
- ``final``: place within the collection after the title boost, and the score
  handed to the results, lower = better.
- ``titleBoost``: ``applied`` and ``delta`` instead, only where a boost was given.
  After a common pass without a metadata filter a passage scored as noise gets none.
"""

import time

from main.utils.performance import delta_ms

SCHEMA_VERSION = 1

VALID_STAGES = ("faiss", "bm25", "rrf", "ce", "final")
VALID_DROP_REASONS = ("noise", "dedup", "missingDoc", "perDocCap", "metadataFilter")


def create_trace(enabled):
    """Factory: returns a real recorder if `enabled`, else a null recorder."""
    return SearchTrace() if enabled else NULL_TRACE


class SearchTrace:
    """Top-level trace, owned by the API server. Holds query info + per-collection traces."""

    enabled = True

    def __init__(self):
        self._t_start = time.monotonic()
        self._query = {
            "raw": None,
            "expanded": None,
            "detectedEntities": [],
            "expansionTerms": [],
            "graphAnswered": False,
            "rerankerSkipped": False,
            "rerankerSkipReason": None,
        }
        self._collections = []
        self._pools = []
        self._response = None

    def set_query_raw(self, text):
        self._query["raw"] = text
        self._query["expanded"] = text

    def set_expansion(self, expanded_text, expansion_terms):
        self._query["expanded"] = expanded_text
        self._query["expansionTerms"] = list(expansion_terms)

    def add_detected_entity(self, entity_id, entity_type, label, matched_span):
        self._query["detectedEntities"].append({
            "id": entity_id,
            "type": entity_type,
            "label": label,
            "matchedSpan": matched_span,
        })

    def set_graph_answered(self, answered):
        self._query["graphAnswered"] = bool(answered)

    def set_reranker_skipped(self, skipped, reason=None):
        self._query["rerankerSkipped"] = bool(skipped)
        self._query["rerankerSkipReason"] = reason

    def start_collection(self, name, indexer, fetch_k):
        coll = CollectionTrace(name=name, indexer=indexer, fetch_k=fetch_k)
        self._collections.append(coll)
        return coll

    def record_pool(self, **pool):
        """Record one pass that ranked several collections as one list."""
        self._pools.append(pool)

    def set_response_meta(self, *, best_score=None, no_confident_results=False,
                          retry_hints=None, dropped_by_min_relevance=0, reranked=True):
        """Record response-level signal: best relevance, whether the response was
        empty/below the requested floor, the retry hints emitted, how many
        results ``min_relevance`` dropped, and whether the reranker ran (when
        False, ``bestScore`` is rank-based). Additive — consumers ignore unknown keys."""
        corrective = self._response.get("corrective") if self._response else None
        self._response = {
            "bestScore": best_score,
            "noConfidentResults": bool(no_confident_results),
            "retryHints": retry_hints,
            "droppedByMinRelevance": int(dropped_by_min_relevance),
            "reranked": bool(reranked),
        }
        if corrective is not None:
            self._response["corrective"] = corrective

    def set_corrective(self, corrective):
        """Attach corrective-rescue metadata to the response block.

        Should be called after ``set_response_meta`` (otherwise the
        ``corrective`` field is created on a bare response block — still
        readable by dashboards, just missing the surrounding signal fields).
        ``corrective`` is the ``{mode, retries, rescueFired, verdict,
        queriesTried}`` dict ``run_corrective_search`` emits."""
        if corrective is None:
            return
        if self._response is None:
            self._response = {}
        self._response["corrective"] = corrective

    def to_dict(self):
        out = {
            "query": dict(self._query),
            "collections": [c.to_dict() for c in self._collections],
            "totalMs": delta_ms(self._t_start, time.monotonic()),
            "schemaVersion": SCHEMA_VERSION,
        }
        if self._pools:
            out["pools"] = [dict(p) for p in self._pools]
        if self._response is not None:
            out["response"] = dict(self._response)
        return out


class CollectionTrace:
    """Per-collection trace. Owned by `DocumentCollectionSearcher.search()`."""

    enabled = True

    def __init__(self, name, indexer, fetch_k):
        self._name = name
        self._indexer = indexer
        self._fetch_k = fetch_k
        self._candidates = {}
        # Keyed by document_id, not chunk_id: a title-match delta is applied to
        # every chunk of that doc, so we record it once and broadcast on output.
        self._title_boosts = {}
        self._not_boosted = set()  # chunk ids of such a doc that did not get it
        self._confidence = None
        self._timings = {}

    def _ensure(self, chunk_id):
        c = self._candidates.get(chunk_id)
        if c is None:
            c = {
                "chunkId": chunk_id,
                "documentId": None,
                "docTitle": None,
                "headings": None,
                "stages": {},
                "kept": True,
                "dropReason": None,
            }
            self._candidates[chunk_id] = c
        return c

    def record_stage(self, stage, chunk_id, rank, score):
        if stage not in VALID_STAGES:
            raise ValueError(f"unknown stage {stage!r}; expected one of {VALID_STAGES}")
        c = self._ensure(chunk_id)
        c["stages"][stage] = {"rank": int(rank), "score": float(score)}

    def annotate_candidate(self, chunk_id, document_id=None, doc_title=None, headings=None):
        """Attach human-readable identifiers once the chunk → doc mapping is loaded."""
        c = self._ensure(chunk_id)
        if document_id is not None:
            c["documentId"] = document_id
        if doc_title is not None:
            c["docTitle"] = doc_title
        if headings is not None:
            c["headings"] = list(headings)

    def record_title_boost(self, document_id, delta):
        self._title_boosts[document_id] = float(delta)

    def record_not_boosted(self, chunk_id):
        self._not_boosted.add(chunk_id)

    def mark_dropped(self, chunk_id, reason):
        if reason not in VALID_DROP_REASONS:
            raise ValueError(f"unknown drop reason {reason!r}; expected one of {VALID_DROP_REASONS}")
        c = self._ensure(chunk_id)
        c["kept"] = False
        c["dropReason"] = reason

    def set_confidence(self, low_confidence, best_score, low_confidence_threshold,
                       noise_threshold, filtered_count):
        self._confidence = {
            "lowConfidence": bool(low_confidence),
            "bestScore": float(best_score) if best_score is not None else None,
            "lowConfidenceThreshold": float(low_confidence_threshold),
            "noiseThreshold": float(noise_threshold),
            "filteredCount": int(filtered_count),
        }

    def set_timings(self, **timings_ms):
        for k, v in timings_ms.items():
            self._timings[k] = int(v)

    def to_dict(self):
        candidates = []
        for c in self._candidates.values():
            out = dict(c)
            out["stages"] = dict(c["stages"])
            doc_id = c.get("documentId")
            if doc_id in self._title_boosts and c["chunkId"] not in self._not_boosted:
                out["stages"]["titleBoost"] = {
                    "applied": True,
                    "delta": self._title_boosts[doc_id],
                }
            candidates.append(out)

        return {
            "name": self._name,
            "indexer": self._indexer,
            "fetchK": self._fetch_k,
            "candidates": candidates,
            "confidence": self._confidence,
            "timingsMs": dict(self._timings),
        }


class NullSearchTrace:
    """No-op trace. Every method is a noop; `start_collection` returns the null collection.

    A single shared instance (`NULL_TRACE`) is fine because nothing mutates state.
    """

    enabled = False

    def set_query_raw(self, text): pass
    def set_expansion(self, expanded_text, expansion_terms): pass
    def add_detected_entity(self, entity_id, entity_type, label, matched_span): pass
    def set_graph_answered(self, answered): pass
    def set_reranker_skipped(self, skipped, reason=None): pass
    def set_response_meta(self, *, best_score=None, no_confident_results=False,
                          retry_hints=None, dropped_by_min_relevance=0, reranked=True): pass
    def set_corrective(self, corrective): pass
    def record_pool(self, **pool): pass

    def start_collection(self, name, indexer, fetch_k):
        return NULL_COLLECTION_TRACE

    def to_dict(self):
        return None


class NullCollectionTrace:
    enabled = False

    def record_stage(self, stage, chunk_id, rank, score): pass
    def annotate_candidate(self, chunk_id, document_id=None, doc_title=None, headings=None): pass
    def record_title_boost(self, document_id, delta): pass
    def record_not_boosted(self, chunk_id): pass
    def mark_dropped(self, chunk_id, reason): pass
    def set_confidence(self, low_confidence, best_score, low_confidence_threshold,
                       noise_threshold, filtered_count): pass
    def set_timings(self, **timings_ms): pass

    def to_dict(self):
        return None


NULL_TRACE = NullSearchTrace()
NULL_COLLECTION_TRACE = NullCollectionTrace()
