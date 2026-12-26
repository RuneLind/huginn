"""Direct unit tests for main.core.search_pipeline.

``search_and_shape`` and ``run_search_request`` are the two shared stages the
HTTP route (``routes/search.py``) and the in-process MCP tool
(``core/mcp_search_tool.py``) both run. They were previously only exercised
transitively through those two call sites; these tests pin them down directly.
"""
import pytest

from main.core.search_pipeline import run_search_request, search_and_shape
from main.core.search_trace import create_trace
from main.graph.graph_search_augmenter import GraphSearchAugmenter
from tests.search_fakes import make_collection, make_reranker


class _FakeSearcher:
    """Records call args; returns a canned raw search response."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return self.response


def _raw_response(*, doc_id="doc-1", url="https://example.com/a", reranked=True, low_confidence=False):
    response = {
        "results": [
            {
                "id": doc_id,
                "url": url,
                "path": f"wiki/{doc_id}.json",
                "matchedChunks": [
                    {"content": {"indexedData": "Some relevant content here.", "heading": "H"},
                     "score": -0.45},
                ],
            }
        ],
        "reranked": reranked,
    }
    if low_confidence:
        response["lowConfidence"] = True
    return response


def _search_kwargs():
    return dict(
        max_number_of_chunks=20,
        max_number_of_documents=10,
        include_matched_chunks_content=True,
    )


class _RecordingAugmenter(GraphSearchAugmenter):
    """No-graph augmenter that records whether enrich_results ran."""

    def __init__(self):
        super().__init__(None)
        self.enrich_calls = []

    def enrich_results(self, results, detected_entities):
        self.enrich_calls.append((results, detected_entities))
        return super().enrich_results(results, detected_entities)


class TestSearchAndShape:

    def test_searches_every_collection_and_shapes(self):
        s1 = make_collection("c1", [(1, "a", 0.1, 2.0)])
        s2 = make_collection("c2", [(1, "b", 0.2, 1.0)])
        augmenter = _RecordingAugmenter()

        results, per_collection, low = search_and_shape(
            {"c1": s1, "c2": s2},
            "the query",
            augmenter=augmenter,
            detected_entities=[],
            trace=create_trace(False),
            title_boost_query="the query",
            search_kwargs=_search_kwargs(),
            shape_kwargs=dict(limit=10),
        )

        assert [text for text, _ in s1.indexer.calls + s2.indexer.calls] == ["the query"] * 2
        assert [name for name, _ in per_collection] == ["c1", "c2"]
        assert [(r["collection"], r["id"]) for r in results] == [("c1", "a"), ("c2", "b")]
        assert low is False
        # enrichment ran on the shaped results
        assert augmenter.enrich_calls and augmenter.enrich_calls[0][0] is results

    def test_low_confidence_propagates(self):
        s1 = _FakeSearcher(_raw_response(low_confidence=True))
        results, _, low = search_and_shape(
            {"c1": s1},
            "q",
            augmenter=GraphSearchAugmenter(None),
            detected_entities=[],
            trace=create_trace(False),
            title_boost_query="q",
            search_kwargs=_search_kwargs(),
            shape_kwargs=dict(limit=10),
        )
        assert low is True

    def test_forwards_search_kwargs(self):
        s1 = _FakeSearcher(_raw_response())
        search_and_shape(
            {"c1": s1},
            "q",
            augmenter=GraphSearchAugmenter(None),
            detected_entities=[],
            trace=create_trace(False),
            title_boost_query="q",
            search_kwargs=dict(max_number_of_chunks=42, max_number_of_documents=7,
                               include_matched_chunks_content=True),
            shape_kwargs=dict(limit=10),
        )
        assert s1.calls[0]["max_number_of_chunks"] == 42
        assert s1.calls[0]["max_number_of_documents"] == 7


def _run(target_searchers, *, raw_query="q", search_query=None, augmenter=None,
         graph_answer=None, min_relevance=None, corrective_mode="off", limit=10):
    return run_search_request(
        target_searchers,
        raw_query=raw_query,
        search_query=search_query if search_query is not None else raw_query,
        augmenter=augmenter or GraphSearchAugmenter(None),
        detected_entities=[],
        graph_answer=graph_answer,
        trace=create_trace(False),
        search_kwargs=_search_kwargs(),
        shape_kwargs=dict(limit=limit),
        min_relevance=min_relevance,
        corrective_mode=corrective_mode,
    )


class TestRunSearchRequest:

    def test_returns_shaped_response_without_internal_fields(self):
        response = _run({"c1": _FakeSearcher(_raw_response())})
        assert len(response["results"]) == 1
        first = response["results"][0]
        assert first["collection"] == "c1"
        assert "relevance" in first and 0.0 <= first["relevance"] <= 1.0
        assert "_score" not in first
        assert "_reranked" not in first
        for chunk in first["matchedChunks"]:
            assert "score" not in chunk

    def test_uses_search_query_for_search_and_raw_query_for_title_boost(self):
        searcher = _FakeSearcher(_raw_response())
        _run({"c1": searcher}, raw_query="raw", search_query="expanded query")
        assert searcher.calls[0]["query"] == "expanded query"
        assert searcher.calls[0]["title_boost_query"] == "raw"

    def test_graph_answer_merged_only_when_truthy(self):
        with_answer = _run({"c1": _FakeSearcher(_raw_response())}, graph_answer="the answer")
        assert with_answer["graph_answer"] == "the answer"
        without = _run({"c1": _FakeSearcher(_raw_response())}, graph_answer=None)
        assert "graph_answer" not in without

    def test_low_confidence_merged(self):
        response = _run({"c1": _FakeSearcher(_raw_response(low_confidence=True))})
        assert response["lowConfidence"] is True
        clean = _run({"c1": _FakeSearcher(_raw_response(low_confidence=False))})
        assert "lowConfidence" not in clean

    def test_reranked_true_when_all_collections_reranked(self):
        response = _run({
            name: make_collection(name, [(1, "a", 0.1, 2.0)], reranker=make_reranker(lambda text: 0.9))
            for name in ("c1", "c2")
        })
        assert response["reranked"] is True

    def test_reranked_false_when_any_collection_not_reranked(self):
        # Scores of two kinds do not compare, so one collection that cannot be
        # scored leaves the whole answer unscored.
        response = _run({
            "c1": make_collection("c1", [(1, "a", 0.1, 2.0)], reranker=make_reranker(lambda text: 0.9)),
            "c2": make_collection("c2", [(1, "b", 0.2, 1.0)]),
        })
        assert response["reranked"] is False

    def test_min_relevance_empties_results_and_signals(self):
        response = _run({"c1": _FakeSearcher(_raw_response())}, min_relevance=0.99)
        assert response["results"] == []
        assert response["noConfidentResults"] is True
