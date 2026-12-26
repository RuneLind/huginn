# Search-path invariants

Load-bearing conventions in the search pipeline. None of these are enforced by
types — they hold by convention across several files, so know them before
changing scoring, response shaping, or collection reloading.

## 1. Lower score = better, everywhere inside the pipeline

L2 distances, negated RRF scores, and cross-encoder scores are all treated as
ascending-sort throughout the internal path (`DocumentCollectionSearcher`,
result merging, chunk sorting). Conversion to a 0.0–1.0 relevance
(higher = better) happens **only** at the formatter boundary
(`normalize_score` in `main/core/search_response_formatter.py`). A single sign
error anywhere in the chain reverses ranking silently — there is no assertion
that catches it.

Two places hold higher = better for a moment: `HybridSearchIndexer` and
`rank_as_one` (`main/core/pooled_search.py`) sort fused scores descending, and
the cross-encoder's own scores are descending too. Both are negated before they
reach `DocumentCollectionSearcher.finish`.

## 2. `reranked` is a calibration honesty contract, not a flag

When the cross-encoder didn't run, results carry rank-based relevance — an
ordering hint, not a confidence estimate. The formatter therefore caps
non-reranked relevance at `NON_RERANKED_MAX_RELEVANCE` (0.75), overrides
per-result relevance by rank, and `confidence_band` never returns `"high"` for
non-reranked results. Consumers (notably Muninn) depend on this: `bestScore`
from a non-reranked response must not be read as a real confidence estimate.
Don't "fix" the cap.

An answer over several collections is scored as a whole or not at all (number
6), so `reranked` has one value for all of its results. `lowConfidence` also
speaks of the whole answer: a scored answer in which every hit is weak. One
collection with only weak hits beside a good one does not set it. When the
corrective rescue searches a second time, the flag goes away if that search was
scored and found better than weak hits; if it found nothing, only weak hits, or
was not scored, the flag stays.

## 3. Confidence thresholds have one source of truth

The raw cross-encoder thresholds (`LOW_CONFIDENCE_THRESHOLD`,
`NOISE_THRESHOLD`, `HIGH_CONFIDENCE_RAW_SCORE`) live in
`search_response_formatter.py`; the relevance-space band constants
(`HIGH_CONFIDENCE_RELEVANCE`, `MEDIUM_CONFIDENCE_RELEVANCE`) are **derived**
from them via `normalize_score` at import time, and
`DocumentCollectionSearcher` imports the raw thresholds for its filtering
policy. Change the thresholds or the sigmoid in one place and both layers move
together — don't reintroduce hardcoded copies.

## 4. Searcher mappings are frozen per lifetime, swapped atomically

`DocumentCollectionSearcher` loads the index→document mapping once in
`__init__` and pairs it with the in-memory index for the searcher's lifetime.
A background collection update rewrites the mapping on disk with a new
chunk-id range; re-reading it per search would desync it from the frozen
in-memory index mid-update. `KnowledgeStore.reload_collection` builds a fresh
searcher and swaps the `(index, mapping)` pair in atomically under the store
lock. This is the decision that makes background rebuilds safe against
in-flight searches — never add a "refresh mapping" shortcut to a live
searcher.

## 5. The four search entry points are intentionally not one path

- **HTTP API** (`main/routes/search.py`) and **in-process MCP**
  (`main/core/mcp_search_tool.py`, used by the stdio adapters) share the
  `search_and_shape` orchestration in `main/core/search_pipeline.py`.
- **`knowledge_api_mcp_adapter.py`** is a thin httpx *client* over
  `/api/search` — it renders, it doesn't search.
- **`collection_search_cmd_adapter.py`** deliberately bypasses shaping, graph
  augmentation, and corrective retry: it dumps raw `searcher.search()` output
  as a debug path.

"Consolidate all entry points onto one pipeline" is a non-goal; only the two
in-process paths are meant to converge.

`search_and_shape` calls `DocumentCollectionSearcher.search` for one collection
and `pooled_search.search_as_one` for several. The two share the steps before
and after scoring (`fetch_candidates`, `finish`); don't give either its own copy.

## 6. Several collections have one order

`search_as_one` ranks the hits of all collections as one list and scores the
best of it in one pass: twice as many as a single collection would score
(`POOL_FACTOR`). The first 3 of each collection by its own ranking
(`FIRST_OF_EACH`) are always among them, also when that makes more. Distances
favour passages in the language of the query, so without that share a collection
in another language can be left out with good hits. An unscored search has no
such share: it keeps the first of the common list, as many as a single
collection keeps.

The scores of the results compare across collections, which is what lets
`shape_search_results` merge by score. The order the collections were loaded in
never decides a tie: between equal hits in one of the two lists the collection's
name does, between equal fused scores the place by distance, and between equal
cross-encoder scores the place in the common list. It all rests on four things:

- **One embedder.** FAISS hits are ordered by distance over all collections.
  Distances compare only because `KnowledgeStore` gives every collection the
  same `shared_embedder`. A collection with an embedder of its own must not
  join the common list. In a mixed request, where an aliased collection is
  searched with an alias in place of a name, the two query vectors differ by
  that word; the distances are then compared as if they did not.
- **BM25 by turns.** A word's weight depends on how common it is in the
  collection, so BM25 scores do not compare. Every collection's best hit comes
  first, then every collection's second; the score decides only within a turn.
- **One kind of score.** Fused scores are around -0.03 and cross-encoder scores
  between -1 and 0, so a list with both would be sorted by which kind a hit has.
  When any collection would skip scoring (no reranker, the caller opted out, an
  English query), nothing is scored. Never merge scored and unscored hits.
- **One cross-encoder.** `search_as_one` scores everything with the first
  searcher's reranker. `KnowledgeStore` gives every collection the same
  `shared_reranker`. A collection with a model of its own must not join the
  common list.

The title boost scales with the spread of the scores. All collections share one:
that of the best hits, as many as a single collection keeps, or with a metadata
filter that of all kept hits. A single hit in all has no spread and gets no
boost, as in one collection. The shared spread can be wider than the spread
within one collection, so a boost could lift noise over the line. A passage the
cross-encoder scored as noise is therefore not boosted here, and the noise
filter judges a document by its best passage before the boost. A search in one
collection, or with a metadata filter, boosts such a passage too.

A metadata filter runs after the ranking. With one, each collection keeps the
hits it would keep in a search alone, before scoring and again after it, and the
common list only decides their order. Otherwise a collection near the query could
push out the one that holds the filtered documents. For the same reason no
document is cut before the filter has run. Scoring then costs as much as
searching each collection alone.
