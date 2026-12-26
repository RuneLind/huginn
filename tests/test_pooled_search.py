"""Several collections searched together: one order, scored once.

``TestOneOrder`` tests the ranking over plain lists. The rest goes through
``search_and_shape`` / ``run_search_request`` with real searchers over fake
indexes (``tests/search_fakes.py``).

With ``CHUNKS`` = 6 one collection keeps 9 hits and scores 13; several together
score 26 and keep them all, or keep 9 when nothing is scored.
"""
import json
import logging
from collections import Counter
from itertools import permutations
from types import SimpleNamespace

import pytest

from main.core import documents_collection_searcher as searcher_module
from main.core import pooled_search, search_policy
from main.core.search_pipeline import run_search_request, search_and_shape
from main.core.search_trace import NullCollectionTrace, create_trace
from main.graph.graph_search_augmenter import GraphSearchAugmenter
from main.privacy.alias_registry import AliasRegistry
from tests.search_fakes import make_collection, make_reranker, scored_pairs
from tests.test_privacy_pipeline import FIXTURE_MAP

NAME, ALIAS = "Ada Example", "dev-01"  # invented, from FIXTURE_MAP
CHUNKS, KEPT, SCORED = 6, 9, 13
SCORED_TOGETHER = 26


def _rows(first_id, count, *, distance, bm25=None, title="page"):
    """``count`` one-chunk documents, each a little further away than the last."""
    return [(first_id + n, f"{title}-{first_id + n}", distance + n / 1000,
             None if bm25 is None else bm25 - n / 1000) for n in range(count)]


def _shape(searchers, query="harvest", *, title_boost_query=None, limit=10, skip_reranker=False,
           trace=None, filters=None, documents=50, **kwargs):
    return search_and_shape(
        searchers, query,
        augmenter=GraphSearchAugmenter(None), detected_entities=[],
        trace=trace or create_trace(False),
        title_boost_query=title_boost_query or query,
        search_kwargs=dict(max_number_of_chunks=CHUNKS, max_number_of_documents=documents,
                           include_matched_chunks_content=True, skip_reranker=skip_reranker),
        shape_kwargs=dict(limit=limit, **(filters or {})), **kwargs)


def _run(searchers, query="harvest", *, corrective="off", trace=None, skip_reranker=False):
    return run_search_request(
        searchers, raw_query=query, search_query=query,
        augmenter=GraphSearchAugmenter(None), detected_entities=[], graph_answer=None,
        trace=trace or create_trace(False),
        search_kwargs=dict(max_number_of_chunks=CHUNKS, max_number_of_documents=10,
                           include_matched_chunks_content=True, skip_reranker=skip_reranker),
        shape_kwargs=dict(limit=10), min_relevance=None, corrective_mode=corrective)


def _places(trace, stage):
    return {coll["name"]: sorted(c["stages"][stage]["rank"] for c in coll["candidates"]
                                 if stage in c["stages"])
            for coll in trace.to_dict()["collections"]}


def _ids(results):
    return [(r["collection"], r["id"]) for r in results]


class TestOneOrder:
    """``rank_as_one`` takes ``{collection: {"faiss"|"bm25": [(id, place, score)]}}``."""

    @staticmethod
    def _rank(lists):
        from main.core.pooled_search import rank_as_one
        return rank_as_one(lists)

    def test_faiss_hits_are_ordered_by_distance_over_the_collections(self):
        ranked = self._rank({
            "notes": {"faiss": [(1, 0, 0.30), (2, 1, 0.40)]},
            "articles": {"faiss": [(7, 0, 0.10), (8, 1, 0.35)]},
        })
        assert [hit for hit, _ in ranked] == [
            ("articles", 7), ("notes", 1), ("articles", 8), ("notes", 2)]
        assert [score for _, score in ranked] == pytest.approx([1 / 60, 1 / 61, 1 / 62, 1 / 63])

    def test_bm25_hits_take_turns_and_a_turn_is_ordered_by_score(self):
        ranked = self._rank({
            "notes": {"bm25": [(1, 0, -3.0), (2, 1, -2.0)]},
            "articles": {"bm25": [(7, 0, -20.0), (8, 1, -19.0), (9, 2, -18.0)]},
        })
        assert [hit for hit, _ in ranked] == [
            ("articles", 7), ("notes", 1), ("articles", 8), ("notes", 2), ("articles", 9)]

    def test_a_hit_in_both_lists_gets_the_sum(self):
        ranked = self._rank({
            "notes": {"faiss": [(1, 0, 0.1), (2, 1, 0.2)], "bm25": [(2, 0, -5.0)]},
            "articles": {"faiss": [(7, 0, 0.15)], "bm25": []},
        })
        assert ranked[0] == (("notes", 2), pytest.approx(1 / 62 + 1 / 60))
        assert [hit for hit, _ in ranked[1:]] == [("notes", 1), ("articles", 7)]

    def test_a_collection_with_faiss_only_and_an_empty_one(self):
        ranked = self._rank({
            "notes": {"faiss": [(1, 0, 0.2)], "bm25": [(1, 0, -5.0)]},
            "articles": {"faiss": [(7, 0, 0.1)]},
            "empty": {"faiss": [], "bm25": []},
        })
        assert [hit for hit, _ in ranked] == [("notes", 1), ("articles", 7)]
        assert self._rank({"empty": {}}) == []

    def test_the_same_chunk_id_in_two_collections_stays_two_hits(self):
        ranked = self._rank({
            "notes": {"faiss": [(1, 0, 0.1)], "bm25": [(1, 0, -5.0)]},
            "articles": {"faiss": [(1, 0, 0.2)], "bm25": [(1, 0, -4.0)]},
        })
        assert ranked == [(("notes", 1), pytest.approx(2 / 60)),
                          (("articles", 1), pytest.approx(2 / 61))]

    @pytest.mark.parametrize("kind, order", [
        ("faiss", [("articles", 2), ("articles", 1), ("notes", 2), ("notes", 1)]),
        ("bm25", [("articles", 2), ("notes", 2), ("articles", 1), ("notes", 1)]),
    ])
    def test_the_name_decides_between_equal_hits(self, kind, order):
        """Inside a collection its own order stays: 2 before 1."""
        rows = [(2, 0, 0.5), (1, 1, 0.5)]
        for names in permutations(("articles", "notes")):
            ranked = self._rank({name: {kind: rows} for name in names})
            assert [hit for hit, _ in ranked] == order


class TestLoadOrder:

    IDENTICAL = dict.fromkeys(("articles", "notes", "wiki"), dict(distance=0.1, bm25=3.0))
    # Nearest in one and best by words in another: fused scores are equal too.
    DIFFERENT = {"articles": dict(distance=0.2, bm25=9.0), "notes": dict(distance=0.1, bm25=3.0),
                 "wiki": dict(distance=0.3)}

    @pytest.mark.parametrize("skip_reranker", [True, False])
    @pytest.mark.parametrize("rows", [IDENTICAL, DIFFERENT])
    def test_the_answer_is_the_same_for_every_load_order(self, rows, skip_reranker):
        reranker = make_reranker(lambda text: 0.9)
        answers = [_shape({name: make_collection(name, _rows(1, 20, **rows[name]), reranker=reranker)
                           for name in names}, skip_reranker=skip_reranker)[0]
                   for names in permutations(rows)]
        assert len(answers[0]) == (KEPT if skip_reranker else 10)  # 10 is the limit
        assert answers == [answers[0]] * 6


class TestOptions:

    @pytest.mark.parametrize("skip_reranker", [True, False])
    def test_text_and_document_limit_reach_every_collection(self, skip_reranker):
        reranker = make_reranker(lambda text: 0.9)
        results, _, _ = _shape({n: make_collection(n, _rows(1, 3, distance=0.1, bm25=1.0), reranker=reranker)
                                for n in ("articles", "notes")}, documents=1, skip_reranker=skip_reranker)
        assert [(r["id"], [c["content"] for c in r["matchedChunks"]]) for r in results] == [
            ("page-1", ["articles 1"]), ("page-1", ["notes 1"])]

    def test_a_document_is_read_again_in_the_next_search(self):
        searchers = {n: make_collection(n, _rows(1, 1, distance=0.1)) for n in ("articles", "notes")}
        _shape(searchers)
        searchers["notes"].persister.files["notes/documents/page-1.json"] = json.dumps(
            {"text": "new", "chunks": [{"indexedData": "new"}]})
        results, _, _ = _shape(searchers)
        assert [r["matchedChunks"][0]["content"] for r in results] == ["articles 1", "new"]


class TestUnscoredOrder:

    def test_the_closer_collection_comes_first_whatever_was_loaded_first(self):
        def collections():
            return {"notes": make_collection("notes", _rows(1, 4, distance=0.5, bm25=2.0)),
                    "articles": make_collection("articles", _rows(1, 4, distance=0.1, bm25=9.0))}

        loaded = collections()
        forward, _, _ = _shape(loaded)
        backward, _, _ = _shape(dict(reversed(loaded.items())))
        assert _ids(forward) == _ids(backward)
        assert _ids(forward)[0] == ("articles", "page-1")

    @pytest.mark.parametrize("near, by_words", [("notes", "articles"), ("articles", "notes")])
    def test_at_equal_fused_scores_the_nearest_comes_first(self, near, by_words):
        """Each is first in one list only. Neither the load order nor the name decides."""
        searchers = {near: make_collection(near, [(1, "a", 0.1, None)]),
                     by_words: make_collection(by_words, [(1, "c", None, 9.0)])}
        for names in permutations(searchers):
            results, _, _ = _shape({name: searchers[name] for name in names})
            assert _ids(results) == [(near, "a"), (by_words, "c")]

    def test_a_collection_without_bm25_takes_part(self):
        results, _, _ = _shape({
            "notes": make_collection("notes", _rows(1, 2, distance=0.5, bm25=3.0)),
            "articles": make_collection("articles", _rows(1, 2, distance=0.1)),
            "empty": make_collection("empty", []),
        })
        assert sorted(_ids(results)) == [("articles", "page-1"), ("articles", "page-2"),
                                         ("notes", "page-1"), ("notes", "page-2")]

    def test_a_missing_faiss_place_is_not_a_hit(self):
        """FAISS fills up with id -1 when it has too few passages."""
        faiss_only = make_collection("articles", _rows(1, 1, distance=0.1))
        faiss_only.indexer._results.append((-1, 3.4e38))
        trace = create_trace(True)
        _shape({"notes": make_collection("notes", _rows(1, 2, distance=0.5, bm25=3.0)),
                "articles": faiss_only}, trace=trace)
        assert [c["chunkId"] for c in trace.to_dict()["collections"][1]["candidates"]] == [1]

    def test_keeps_what_one_collection_keeps(self):
        _, per_collection, _ = _shape({
            name: make_collection(name, _rows(1, 20, distance=0.1, bm25=3.0))
            for name in ("notes", "articles", "wiki")})
        assert sum(len(found["results"]) for _, found in per_collection) == KEPT


class TestScoredOnce:

    def test_one_call_with_the_best_of_the_common_order(self):
        reranker = make_reranker(lambda text: 0.9)
        searchers = {
            "notes": make_collection("notes", _rows(1, 5, distance=0.5, bm25=1.0), reranker=reranker),
            "articles": make_collection("articles", _rows(1, 20, distance=0.1), reranker=reranker),
            "wiki": make_collection("wiki", _rows(1, 20, distance=0.9), reranker=reranker),
        }
        _, per_collection, _ = _shape(searchers)
        calls = scored_pairs(reranker)
        assert len(calls) == 1
        assert len(calls[0]) == SCORED_TOGETHER
        # The five in both lists, then the nearest; wiki is furthest away.
        assert [text for _, text in calls[0]] == (
            [f"notes {n}" for n in range(1, 6)] + [f"articles {n}" for n in range(1, 14)]
            + [f"wiki {n}" for n in range(1, 9)])
        assert sum(len(found["results"]) for _, found in per_collection) == SCORED_TOGETHER
        assert all(found["reranked"] for _, found in per_collection)

    @staticmethod
    def _near_and(far_hits, model):
        """``near`` alone could fill the scored list."""
        reranker = make_reranker(model)
        return reranker, {
            "near": make_collection("near", _rows(1, 40, distance=0.1, bm25=1.0), reranker=reranker),
            "far": make_collection("far", far_hits, reranker=reranker)}

    def test_the_best_hits_of_a_far_collection_are_scored_and_found(self):
        reranker, searchers = self._near_and(
            _rows(1, 40, distance=0.8), lambda text: 0.9 if text == "far 1" else 0.3)
        results, _, _ = _shape(searchers)
        (pairs,) = scored_pairs(reranker)
        assert [text for _, text in pairs] == (
            [f"near {n}" for n in range(1, 24)] + [f"far {n}" for n in range(1, 4)])
        assert _ids(results)[0] == ("far", "page-1")

    def test_a_collections_own_first_hits_are_those_of_both_its_lists(self):
        """6 to 8 are neither the nearest nor the best by words, but in both lists."""
        reranker, searchers = self._near_and(
            _rows(1, 5, distance=0.8) + _rows(6, 3, distance=0.9, bm25=1.0)
            + [(n, f"page-{n}", None, 9.0) for n in range(10, 40)], lambda text: 0.5)
        _shape(searchers)
        (pairs,) = scored_pairs(reranker)
        assert [text for _, text in pairs if "far" in text] == ["far 6", "far 7", "far 8"]
        assert len(pairs) == SCORED_TOGETHER

    def test_a_collection_with_fewer_hits_leaves_its_share_to_the_others(self):
        reranker, searchers = self._near_and(_rows(1, 1, distance=0.8), lambda text: 0.5)
        searchers["far"].indexer._results += [(-1, 3.4e38)] * 2
        _shape(searchers)
        assert Counter(text.split()[0] for _, text in scored_pairs(reranker)[0]) == {"near": 25, "far": 1}

    def test_many_collections_still_have_three_each(self):
        reranker = make_reranker(lambda text: 0.5)
        names = [f"notes-{n}" for n in range(10)]
        _shape({name: make_collection(name, _rows(1, 20, distance=0.1 * n, bm25=1.0), reranker=reranker)
                for n, name in enumerate(names)})
        (pairs,) = scored_pairs(reranker)
        assert sorted(text for _, text in pairs) == [f"{name} {n}" for name in names for n in (1, 2, 3)]

    def test_an_unscored_search_has_no_share_for_each_collection(self):
        _, searchers = self._near_and(_rows(1, 40, distance=0.8), None)
        results, per_collection, _ = _shape(searchers, skip_reranker=True)
        assert _ids(results) == [("near", f"page-{n}") for n in range(1, KEPT + 1)]
        assert sum(len(found["results"]) for _, found in per_collection) == KEPT

    @staticmethod
    def _one_long_document(reranker):
        """Its passages take the first ``KEPT`` places by score; ``note`` and ``harvest-log`` come after."""
        return {"long": make_collection("long", [(n, "long", 0.1, 1.0) for n in range(1, KEPT + 1)],
                                        reranker=reranker),
                "notes": make_collection("notes", [(50, "note", 0.2, 1.0), (60, "harvest-log", 0.3, 1.0)],
                                         reranker=reranker)}

    def test_a_good_hit_far_down_is_shown_when_the_answer_has_room(self):
        results, _, _ = _shape(self._one_long_document(
            make_reranker(lambda text: 0.9 - int(text.split()[1]) / 100)))
        assert [r["id"] for r in results] == ["long", "note", "harvest-log"]

    @pytest.mark.parametrize("filters, spread", [({}, 0.08), (dict(project="p"), 0.59)])
    def test_the_spread_is_that_of_the_first_hits_only(self, filters, spread):
        """Scores 0.89 to 0.81, then 0.4 and 0.3. With a filter all of them count."""
        trace = create_trace(True)
        _shape(self._one_long_document(
            make_reranker(lambda text: 0.9 - int(text.split()[1]) / 100)), trace=trace, filters=filters)
        stages = {c["chunkId"]: c["stages"] for c in trace.to_dict()["collections"][1]["candidates"]}
        assert stages[60]["titleBoost"]["delta"] == pytest.approx(-spread / 2)

    def test_every_collection_is_asked_for_as_many_candidates_as_alone(self):
        reranker = make_reranker(lambda text: 0.9)
        searchers = {n: make_collection(n, _rows(1, 2, distance=0.1, bm25=1.0), reranker=reranker)
                     for n in ("notes", "articles")}
        _shape(searchers)
        _shape(searchers, skip_reranker=True)
        for searcher in searchers.values():
            assert searcher.indexer.calls == [("harvest", SCORED), ("harvest", KEPT)]

    def test_the_model_decides_the_order_over_the_collections(self):
        model = {"notes 1": 0.4, "notes 2": 0.9, "articles 1": 0.6, "articles 2": 0.2}
        reranker = make_reranker(model.get)
        results, _, _ = _shape({
            n: make_collection(n, _rows(1, 2, distance=d, bm25=1.0, title=n), reranker=reranker)
            for n, d in (("notes", 0.1), ("articles", 0.2))})
        assert [r["id"] for r in results] == ["notes-2", "articles-1", "notes-1", "articles-2"]

    def test_each_pair_has_the_text_its_collection_was_searched_with(self):
        reranker = make_reranker(lambda text: 0.9)
        searchers = {
            "aliased": make_collection("aliased", _rows(1, 2, distance=0.1, bm25=1.0), reranker=reranker),
            "plain": make_collection("plain", _rows(1, 2, distance=0.1, bm25=1.0), reranker=reranker),
        }
        _shape(searchers, ALIAS, unaliased_query=NAME, unaliased_title_boost_query=NAME,
               alias_registries={"aliased": AliasRegistry(FIXTURE_MAP), "plain": None})
        (pairs,) = scored_pairs(reranker)
        assert set(pairs) == {(ALIAS, "aliased 1"), (ALIAS, "aliased 2"),
                              (NAME, "plain 1"), (NAME, "plain 2")}

    def test_nothing_found_does_not_call_the_model(self):
        reranker = make_reranker(lambda text: 0.9)
        response = _run({n: make_collection(n, [], reranker=reranker) for n in ("notes", "articles")})
        assert response["results"] == []
        assert scored_pairs(reranker) == []


class TestNothingScored:

    @pytest.mark.parametrize("reason, query, skip, with_model", [
        ("caller_opted_out", "harvest", True, True),
        ("english_query", "how do we plan the garden harvest", False, True),
        ("no_reranker", "harvest", False, False),
    ])
    def test_one_reason_is_enough(self, reason, query, skip, with_model):
        reranker = make_reranker(lambda text: 0.9)
        trace = create_trace(True)
        # The one without a model first: the next, with the same text, must not hide it.
        response = _run({
            "notes": make_collection("notes", _rows(1, 20, distance=0.1, bm25=1.0),
                                     reranker=reranker if with_model else None),
            "articles": make_collection("articles", _rows(1, 20, distance=0.2, bm25=2.0), reranker=reranker),
        }, query, skip_reranker=skip, trace=trace)
        assert scored_pairs(reranker) == []
        assert response["reranked"] is False
        assert response["bestScore"] == 0.75
        assert trace.to_dict()["query"]["rerankerSkipReason"] == reason

    def test_english_in_one_text_only_is_enough(self, monkeypatch):
        """An aliased and a plain collection are searched with different texts."""
        monkeypatch.setattr(searcher_module, "detect", lambda text: "en" if NAME in text else "no")
        reranker = make_reranker(lambda text: 0.9)
        _, per_collection, _ = _shape(
            {n: make_collection(n, _rows(1, 3, distance=0.1, bm25=1.0), reranker=reranker)
             for n in ("aliased", "plain")},
            "plan for the garden", unaliased_query=f"plan for {NAME}",
            alias_registries={"aliased": AliasRegistry(FIXTURE_MAP), "plain": None})
        assert scored_pairs(reranker) == []
        assert [found["reranked"] for _, found in per_collection] == [False, False]

    def test_the_language_is_detected_once_per_text(self, monkeypatch):
        seen = []
        monkeypatch.setattr(searcher_module, "detect", lambda text: seen.append(text) or "no")
        reranker = make_reranker(lambda text: 0.9)
        _shape({n: make_collection(n, _rows(1, 2, distance=0.1, bm25=1.0), reranker=reranker)
                for n in ("notes", "articles", "wiki")}, "plan for hagen i vinter")
        assert seen == ["plan for hagen i vinter"]


class TestFilter:

    @pytest.mark.parametrize("filters", [dict(project="p"), dict(git_branch="b"), dict(tags="t")])
    def test_scores_as_many_for_each_collection_as_alone(self, filters):
        reranker = make_reranker(lambda text: 0.9)
        searchers = {n: make_collection(n, _rows(1, 20, distance=0.1, bm25=1.0), reranker=reranker)
                     for n in ("notes", "articles", "wiki")}
        _, per_collection, _ = _shape(searchers, filters=filters)
        (pairs,) = scored_pairs(reranker)
        # In the common order: every collection's first, then every second.
        assert [text.split()[1] for _, text in pairs] == [
            str(n) for n in range(1, SCORED + 1) for _ in searchers]
        # Cutting back to one collection's share here would starve the filter.
        assert sum(len(found["results"]) for _, found in per_collection) == 3 * KEPT

    @pytest.mark.parametrize("skip_reranker", [True, False])
    def test_a_near_collection_leaves_the_others_their_share(self, skip_reranker):
        """``near`` alone could fill the shares of both."""
        reranker = make_reranker(
            lambda text: 0.9 if "near" in text else 0.5 - int(text.split()[1]) / 1000)
        results, _, _ = _shape({
            "near": make_collection("near", _rows(1, 40, distance=0.1, bm25=1.0),
                                    reranker=reranker, metadata={"project": "a"}),
            "far": make_collection("far", _rows(1, 40, distance=0.8),
                                   reranker=reranker, metadata={"project": "b"}),
        }, filters=dict(project="b"), skip_reranker=skip_reranker)
        assert _ids(results) == [("far", f"page-{n}") for n in range(1, KEPT + 1)]
        assert [len(pairs) for pairs in scored_pairs(reranker)] == ([] if skip_reranker else [2 * SCORED])

    @staticmethod
    def _near_and_mixed(count, reranker):
        """``far`` finds project b by distance and project a by words; ``near`` is before both."""
        return {
            "near": make_collection("near", _rows(1, 60, distance=0.1, bm25=9.0),
                                    reranker=reranker, metadata={"project": "a"}),
            "far": make_collection(
                "far", _rows(1, count, distance=0.5, title="b")
                + [(100 + n, f"a-{n}", None, 9.0 - n / 1000) for n in range(1, count + 1)],
                reranker=reranker, metadata=lambda title: {"project": title[0]})}

    @pytest.mark.parametrize("skip_reranker", [True, False])
    def test_a_near_collection_does_not_change_which_hits_a_far_one_keeps(self, skip_reranker):
        reranker = make_reranker(lambda text: 0.9 - int(text.split()[1]) / 1000)
        searchers = self._near_and_mixed(40, reranker)
        options = dict(filters=dict(project="b"), limit=3, skip_reranker=skip_reranker)
        alone, _, _ = _shape({"far": searchers["far"]}, **options)
        together, _, _ = _shape(searchers, **options)
        assert _ids(together) == _ids(alone) == [("far", f"b-{n}") for n in (1, 2, 3)]

    @pytest.mark.parametrize("skip_reranker", [True, False])
    def test_no_document_is_cut_before_the_filter(self, skip_reranker):
        """Few enough passages that none is cut; the filtered documents are the last of ``far``."""
        reranker = make_reranker(lambda text: 0.5 if int(text.split()[1]) > 100 else 0.4)
        results, _, _ = _shape(self._near_and_mixed(4, reranker), filters=dict(project="b"),
                               documents=3, skip_reranker=skip_reranker)
        assert _ids(results) == [("far", f"b-{n}") for n in range(1, 5)]

    def test_equal_scores_are_cut_as_in_that_collection_alone(self):
        reranker = make_reranker(lambda text: 0.5)
        searchers = self._near_and_mixed(40, reranker)
        _, alone, _ = _shape({"far": searchers["far"]})
        _, together, _ = _shape(searchers, filters=dict(project="b"))
        kept = [{d["id"] for d in dict(found)["far"]["results"]} for found in (alone, together)]
        assert len(kept[0]) == KEPT
        assert kept[0] == kept[1]

    def test_an_empty_filter_is_no_filter(self):
        reranker = make_reranker(lambda text: 0.9)
        _shape({n: make_collection(n, _rows(1, 20, distance=0.1, bm25=1.0), reranker=reranker)
                for n in ("notes", "articles")}, filters=dict(project=None, git_branch=None, tags=None))
        assert len(scored_pairs(reranker)[0]) == SCORED_TOGETHER

    def test_the_places_in_the_trace_are_those_in_the_common_list(self):
        """The 27 passages ``near`` found come before the first one of ``far``."""
        trace = create_trace(True)
        _shape({"near": make_collection("near", _rows(1, 40, distance=0.1, bm25=1.0)),
                "far": make_collection("far", _rows(1, 40, distance=0.8))},
               filters=dict(project="p"), trace=trace)
        assert _places(trace, "rrf") == {"near": list(range(KEPT)), "far": list(range(27, 27 + KEPT))}


class TestTitleBoost:

    def test_the_same_boost_everywhere_also_for_a_single_hit(self):
        model = {"notes 1": 0.9, "notes 2": 0.5, "notes 3": 0.4, "articles 1": 0.3}
        trace = create_trace(True)
        reranker = make_reranker(model.get)
        results, _, _ = _shape({
            "notes": make_collection("notes", [
                (1, "soil", 0.1, 3.0), (2, "harvest-log", 0.2, 2.0), (3, "bees", 0.3, 1.0)],
                reranker=reranker),
            "articles": make_collection("articles", [(1, "harvest-guide", 0.4, 3.0)], reranker=reranker),
        }, trace=trace)
        boosts = {c["docTitle"]: c["stages"].get("titleBoost", {}).get("delta")
                  for coll in trace.to_dict()["collections"] for c in coll["candidates"]}
        # Half of 0.9 - 0.3, for the one query word in the title.
        assert boosts == {"soil": None, "bees": None,
                          "harvest-log": pytest.approx(-0.3), "harvest-guide": pytest.approx(-0.3)}
        assert [r["id"] for r in results] == ["soil", "harvest-log", "harvest-guide", "bees"]

    def test_two_hits_in_all_are_enough(self):
        trace = create_trace(True)
        _shape(self._bees_and_a_guide({"notes 1": 0.9, "articles 1": 0.5}), trace=trace)
        (guide,) = trace.to_dict()["collections"][1]["candidates"]
        assert guide["stages"]["titleBoost"]["delta"] == pytest.approx(-0.2)

    def test_a_single_hit_in_all_gets_none(self):
        trace = create_trace(True)
        reranker = make_reranker(lambda text: 0.5)
        _shape({"articles": make_collection("articles", [(1, "harvest-guide", 0.4, 3.0)], reranker=reranker),
                "empty": make_collection("empty", [], reranker=reranker)}, trace=trace)
        (candidate,) = trace.to_dict()["collections"][0]["candidates"]
        assert "titleBoost" not in candidate["stages"]

    @staticmethod
    def _bees_and_a_guide(model, guide_passages=1):
        reranker = make_reranker(model.get)
        return {"notes": make_collection("notes", [(1, "bees", 0.1, 3.0)], reranker=reranker),
                "articles": make_collection("articles", [
                    (n, "harvest-guide", 0.4, 4.0 - n) for n in range(1, guide_passages + 1)],
                    reranker=reranker)}

    def test_a_title_does_not_lift_noise_beside_a_strong_hit(self):
        response = _run(self._bees_and_a_guide({"notes 1": 0.9, "articles 1": 0.01}))
        assert _ids(response["results"]) == [("notes", "bees")]
        assert "lowConfidence" not in response

    @pytest.mark.parametrize("score, lifted", [(0.09, False), (0.12, True)])
    def test_the_noise_line_decides_what_a_title_lifts(self, score, lifted):
        trace = create_trace(True)
        _shape(self._bees_and_a_guide({"notes 1": 0.9, "articles 1": score}), trace=trace)
        (guide,) = trace.to_dict()["collections"][1]["candidates"]
        assert ("titleBoost" in guide["stages"]) is lifted

    def test_a_title_lifts_the_good_passage_of_a_document_only(self):
        trace = create_trace(True)
        results, _, _ = _shape(self._bees_and_a_guide(
            {"notes 1": 0.8, "articles 1": 0.01, "articles 2": 0.6}, guide_passages=2), trace=trace)
        assert _ids(results) == [("articles", "harvest-guide"), ("notes", "bees")]
        stages = {c["chunkId"]: c["stages"] for c in trace.to_dict()["collections"][1]["candidates"]}
        # Half of 0.8 - 0.01, for the one query word in the title.
        assert stages[2]["titleBoost"]["delta"] == pytest.approx(-0.395)
        assert stages[2]["final"]["score"] == pytest.approx(-0.995)
        assert "titleBoost" not in stages[1]
        assert stages[1]["final"]["score"] == pytest.approx(-0.01)

    def test_a_title_does_not_save_an_answer_of_noise(self):
        response = _run(self._bees_and_a_guide({"notes 1": 0.01, "articles 1": 0.09}),
                        "garden harvest (north)", corrective="auto")
        assert response["results"] == []
        assert response["lowConfidence"] is True
        assert response["corrective"]["rescueFired"]

    def test_a_title_still_counts_in_an_unscored_search(self):
        """Fused scores are all on the noise side of the cross-encoder's line."""
        results, _, _ = _shape(self._bees_and_a_guide({}), skip_reranker=True)
        assert _ids(results) == [("articles", "harvest-guide"), ("notes", "bees")]

    def test_a_search_with_a_filter_still_lifts_noise(self):
        _, per_collection, _ = _shape(self._bees_and_a_guide({"notes 1": 0.9, "articles 1": 0.01}),
                                      filters=dict(project="p"))
        assert [d["id"] for _, found in per_collection for d in found["results"]] == ["bees", "harvest-guide"]

    def test_one_collection_alone_still_lifts_noise(self):
        reranker = make_reranker({"notes 1": 0.9, "notes 2": 0.01}.get)
        results, _, _ = _shape({"notes": make_collection(
            "notes", [(1, "bees", 0.1, 3.0), (2, "harvest-guide", 0.4, 2.0)], reranker=reranker)})
        assert [r["id"] for r in results] == ["bees", "harvest-guide"]

    def test_a_single_hit_in_a_search_of_one_collection_gets_none(self):
        trace = create_trace(True)
        _shape({"articles": make_collection("articles", [(1, "harvest-guide", 0.4, 3.0)])}, trace=trace)
        (candidate,) = trace.to_dict()["collections"][0]["candidates"]
        assert "titleBoost" not in candidate["stages"]


class TestWeakFlag:

    @staticmethod
    def _searchers(scores, reranker_of=make_reranker):
        reranker = reranker_of(lambda text: scores[text.split()[0]])
        return {n: make_collection(n, _rows(1, 2, distance=0.1, bm25=1.0), reranker=reranker)
                for n in scores}

    def test_a_weak_collection_beside_a_good_one(self):
        response = _run(self._searchers({"notes": 0.01, "articles": 0.9}))
        assert [r["collection"] for r in response["results"]] == ["articles", "articles"]
        assert "lowConfidence" not in response

    def test_all_weak(self):
        response = _run(self._searchers({"notes": 0.01, "articles": 0.02}))
        assert response["results"] == []
        assert response["lowConfidence"] is True

    def test_all_weak_beside_a_collection_that_found_nothing(self):
        searchers = self._searchers({"notes": 0.01})
        searchers["empty"] = make_collection("empty", [], reranker=searchers["notes"].reranker)
        assert _run(searchers)["lowConfidence"] is True

    def test_an_unscored_answer(self):
        response = _run(self._searchers({"notes": 0.01, "articles": 0.02}), skip_reranker=True)
        assert response["results"]
        assert "lowConfidence" not in response


def test_no_collection_at_all():
    response = _run({})
    assert (response["results"], response["reranked"]) == ([], True)


class TestRescue:

    def test_the_second_search_is_one_pass_too(self):
        reranker = make_reranker(lambda text: 0.01)
        trace = create_trace(True)
        response = _run({
            n: make_collection(n, _rows(1, 20, distance=0.1, bm25=1.0), reranker=reranker)
            for n in ("notes", "articles", "wiki")
        }, "garden harvest (north)", corrective="auto", trace=trace)
        rescue_query = response["corrective"]["queriesTried"][1]
        calls = scored_pairs(reranker)
        assert [len(pairs) for pairs in calls] == [SCORED_TOGETHER, SCORED_TOGETHER]
        assert {query for query, _ in calls[1]} == {rescue_query}
        assert len(trace.to_dict()["pools"]) == 2

    @staticmethod
    def _rescued(names, second_score, query="garden harvest (north)"):
        """The first search scores 0.01, the second (without the parenthesis) ``second_score``."""
        reranker = make_reranker(None)
        reranker.model.predict.side_effect = lambda pairs, **_: [
            0.01 if "(" in asked else second_score for asked, _ in pairs]
        searchers = {n: make_collection(n, _rows(1, 2, distance=0.1, bm25=1.0), reranker=reranker)
                     for n in names}
        if second_score is None:
            for searcher in searchers.values():
                full, empty = searcher.indexer.search, make_collection("empty", []).indexer.search
                searcher.indexer.search = lambda text, *args, full=full, empty=empty, **kwargs: (
                    full if "(" in text else empty)(text, *args, **kwargs)
        response = _run(searchers, query, corrective="auto")
        assert response["corrective"]["rescueFired"]
        return response

    ONE_AND_SEVERAL = pytest.mark.parametrize("names", [("notes",), ("notes", "articles")])

    @ONE_AND_SEVERAL
    def test_good_hits_in_the_second_search_take_the_weak_flag_away(self, names):
        response = self._rescued(names, 0.9)
        assert {r["confidenceBand"] for r in response["results"]} == {"high"}
        assert "lowConfidence" not in response

    @ONE_AND_SEVERAL
    def test_a_second_search_without_hits_leaves_the_weak_flag(self, names):
        response = self._rescued(names, None)
        assert response["results"] == []
        assert response["lowConfidence"] is True

    @ONE_AND_SEVERAL
    def test_a_second_search_with_weak_hits_leaves_the_weak_flag(self, names, monkeypatch):
        """With a looser noise filter, so that weak hits stay in the answer."""
        monkeypatch.setattr(search_policy, "NOISE_THRESHOLD", 0.0)
        response = self._rescued(names, 0.05)
        assert response["results"]
        assert response["lowConfidence"] is True

    @ONE_AND_SEVERAL
    def test_an_unscored_second_search_leaves_the_weak_flag(self, names, monkeypatch):
        monkeypatch.setattr(searcher_module, "detect", lambda text: "no" if "(" in text else "en")
        response = self._rescued(names, 0.9, "plan for the garden (north)")
        assert response["results"]
        assert response["lowConfidence"] is True


class TestTrace:

    def test_places_and_pools(self):
        model = {"notes 1": 0.3, "notes 2": 0.8, "articles 1": 0.5, "articles 2": 0.2}
        reranker = make_reranker(model.get)
        trace = create_trace(True)
        _shape({
            "notes": make_collection("notes", [(1, "a", 0.4, 2.0), (2, "b", 0.1, 3.0)], reranker=reranker),
            "articles": make_collection("articles", [(1, "c", 0.2, None), (2, "d", 0.3, None)],
                                        reranker=reranker),
        }, trace=trace)
        traced = trace.to_dict()
        assert traced["schemaVersion"] == 1
        places = {(coll["name"], c["chunkId"]): {s: v["rank"] for s, v in c["stages"].items()}
                  for coll in traced["collections"] for c in coll["candidates"]}
        assert places == {
            ("notes", 2): {"faiss": 0, "bm25": 0, "rrf": 0, "ce": 0, "final": 0},
            ("notes", 1): {"faiss": 1, "bm25": 1, "rrf": 1, "ce": 2, "final": 1},
            ("articles", 1): {"faiss": 0, "rrf": 2, "ce": 1, "final": 0},
            ("articles", 2): {"faiss": 1, "rrf": 3, "ce": 3, "final": 1},
        }
        notes = traced["collections"][0]["candidates"][0]["stages"]
        assert notes["rrf"]["score"] == pytest.approx(2 / 60)
        assert notes["ce"]["score"] == pytest.approx(0.8)
        for collection in traced["collections"]:
            assert collection["timingsMs"]["rerank"] == 0
            assert collection["fetchK"] == SCORED
        (pool,) = traced["pools"]
        assert pool.keys() == {"collections", "candidates", "scored", "rankMs", "rerankMs"}
        assert (pool["collections"], pool["candidates"], pool["scored"]) == (2, 4, 4)

    def test_only_the_kept_hits_have_a_common_place(self):
        trace = create_trace(True)
        _shape({n: make_collection(n, _rows(1, 20, distance=0.1, bm25=1.0))
                for n in ("notes", "articles")}, trace=trace)
        traced = trace.to_dict()
        stages = [c["stages"] for coll in traced["collections"] for c in coll["candidates"]]
        assert len(stages) == 40 == traced["pools"][0]["candidates"]
        assert sorted(s["rrf"]["rank"] for s in stages if "rrf" in s) == list(range(KEPT))
        assert traced["pools"][0]["scored"] == 0

    def test_a_hit_scored_as_one_of_its_collections_first_keeps_its_common_place(self):
        """All 39 passages ``near`` found come before the first one of ``far``."""
        trace = create_trace(True)
        reranker = make_reranker(lambda text: 0.5)
        _shape({"near": make_collection("near", _rows(1, 40, distance=0.1, bm25=1.0), reranker=reranker),
                "far": make_collection("far", _rows(1, 40, distance=0.8), reranker=reranker)}, trace=trace)
        assert _places(trace, "rrf") == {"near": list(range(23)), "far": [39, 40, 41]}
        assert trace.to_dict()["pools"][0]["scored"] == SCORED_TOGETHER

    def test_the_model_place_is_recorded_for_all_it_scored(self):
        trace = create_trace(True)
        reranker = make_reranker(lambda text: 0.9)
        _shape({n: make_collection(n, _rows(1, 20, distance=0.1, bm25=1.0), reranker=reranker)
                for n in ("notes", "articles")}, trace=trace)
        stages = [c["stages"] for coll in trace.to_dict()["collections"] for c in coll["candidates"]]
        assert sorted(s["ce"]["rank"] for s in stages if "ce" in s) == list(range(SCORED_TOGETHER))
        assert sum("final" in s for s in stages) == SCORED_TOGETHER

    def test_a_collection_records_its_own_time(self, monkeypatch):
        """A clock that moves only in the index (500 ms) and when a file is read (250 ms)."""
        now = [0.0]

        def takes(seconds, call):
            def timed(*args, **kwargs):
                now[0] += seconds
                return call(*args, **kwargs)
            return timed

        searchers = {n: make_collection(n, _rows(1, files, distance=0.1, bm25=1.0),
                                        reranker=make_reranker(lambda text: 0.9))
                     for n, files in (("articles", 1), ("notes", 2))}
        for searcher in searchers.values():
            searcher.indexer.search = takes(0.5, searcher.indexer.search)
            searcher.persister.read_text_file = takes(0.25, searcher.persister.read_text_file)
        for module in (searcher_module, pooled_search):
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
        trace = create_trace(True)
        _shape(searchers, trace=trace)
        assert [(t["indexFetch"], t["chunkLoad"], t["total"])
                for t in (coll["timingsMs"] for coll in trace.to_dict()["collections"])] == [
            (500, 250, 750), (500, 500, 1000)]

    def test_a_disabled_trace_records_nothing(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("recorded on a disabled trace")

        for method in ("record_stage", "annotate_candidate", "record_title_boost", "set_confidence"):
            monkeypatch.setattr(NullCollectionTrace, method, refuse)
        reranker = make_reranker(lambda text: 0.9)
        results, _, _ = _shape({
            n: make_collection(n, _rows(1, 3, distance=0.1, bm25=1.0, title="harvest"), reranker=reranker)
            for n in ("notes", "articles")})
        assert len(results) == 6


class TestLog:

    @pytest.mark.parametrize("skip", [False, True])
    def test_one_line_per_pass_without_words_from_the_query_or_a_title(self, caplog, skip):
        reranker = make_reranker(lambda text: 0.9)
        with caplog.at_level(logging.INFO):
            _shape({n: make_collection(n, _rows(1, 3, distance=0.1, bm25=1.0, title="secret"),
                                       reranker=reranker)
                    for n in ("notes", "articles")}, "harvest", skip_reranker=skip)
        assert len(caplog.messages) == 1
        assert "2 collections" in caplog.messages[0] and "6 candidates" in caplog.messages[0]
        assert "harvest" not in caplog.text and "secret" not in caplog.text
