"""A search in one collection: the whole response and the calls to the index and
the model, against a recording made before several collections got one order."""
import json
from pathlib import Path

import pytest

from main.core.search_pipeline import run_search_request
from main.core.search_trace import create_trace
from main.graph.graph_search_augmenter import GraphSearchAugmenter
from tests.search_fakes import make_collection, make_reranker, scored_pairs

RECORDING = Path(__file__).parent / "fixtures" / "search" / "one_collection.json"

# The same distances and BM25 places as in a real list: hits in both, in one
# only, two chunks of one document, a title that matches the query.
HITS = [
    (1, "garden-plan", 0.10, 3.0),
    (2, "garden-plan", 0.12, None),
    (3, "winter-boots", 0.14, 9.0),
    (4, "soil", 0.16, 1.0),
    (5, "harvest-notes", None, 5.0),
    (6, "bees", 0.20, None),
    (7, "compost", 0.22, 0.5),
]
MODEL = {1: 0.30, 2: 0.45, 3: 0.90, 4: 0.05, 5: 0.40, 6: 0.02, 7: 0.20}

CASES = {
    "scored": dict(query="harvest", skip_reranker=False),
    "opted out": dict(query="harvest", skip_reranker=True),
    "english": dict(query="how do we plan the garden harvest", skip_reranker=False),
    "rescued": dict(query="harvest plan", skip_reranker=False, corrective="force"),
    "all weak": dict(query="harvest", skip_reranker=False, model=0.01),
}


def run_case(query, skip_reranker, corrective="off", model=None, trace=True):
    reranker = make_reranker(lambda text: model or MODEL[int(text.split()[1])])
    searcher = make_collection("notes", HITS, reranker=reranker)
    recorder = create_trace(trace)
    response = run_search_request(
        {"notes": searcher}, raw_query=query, search_query=query,
        augmenter=GraphSearchAugmenter(None), detected_entities=[], graph_answer=None,
        trace=recorder,
        search_kwargs=dict(max_number_of_chunks=3, max_number_of_documents=4,
                           include_matched_chunks_content=True, skip_reranker=skip_reranker),
        shape_kwargs=dict(limit=4), min_relevance=None, corrective_mode=corrective)
    traced = recorder.to_dict()
    if traced:
        del traced["totalMs"]
        for collection in traced["collections"]:
            collection["timingsMs"] = sorted(collection["timingsMs"])
    return json.loads(json.dumps({
        "response": response, "trace": traced,
        "indexCalls": searcher.indexer.calls, "modelCalls": scored_pairs(reranker),
    }))


@pytest.mark.parametrize("case", CASES)
def test_same_as_recorded(case):
    assert run_case(**CASES[case]) == json.loads(RECORDING.read_text())[case]


@pytest.mark.parametrize("case", CASES)
def test_same_without_a_trace(case):
    recorded = json.loads(RECORDING.read_text())[case]
    assert run_case(**CASES[case], trace=False) == {**recorded, "trace": None}
