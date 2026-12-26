"""Real searchers over fake indexes and a fake cross-encoder, for the search tests.

Fusion, scoring order, title boost, results and trace are the product's own;
only the two indexes, the files on disk and the model are stand-ins.
"""
import json

from main.core.documents_collection_searcher import DocumentCollectionSearcher
from main.indexes.indexers.hybrid_search_indexer import HybridSearchIndexer
from tests.conftest import FakeIndexer, make_mock_reranker


class _RecordingHybrid(HybridSearchIndexer):
    def __init__(self, faiss, bm25):
        super().__init__(FakeIndexer(faiss), FakeIndexer(bm25))
        self.calls = []

    def search(self, text, number_of_results=10, return_breakdown=False):
        self.calls.append((text, number_of_results))
        return super().search(text, number_of_results, return_breakdown=return_breakdown)


class _RecordingFaissOnly(FakeIndexer):
    def __init__(self, faiss):
        super().__init__(faiss)
        self.calls = []

    def get_name(self):
        return "faiss_only"

    def search(self, text, number_of_results=10):
        self.calls.append((text, number_of_results))
        return super().search(text, number_of_results)


class _FakeFiles:
    def __init__(self, files):
        self.files = files

    def read_text_file(self, path):
        return self.files[path]


def make_collection(name, hits, *, reranker=None, cls=DocumentCollectionSearcher, metadata=None):
    """A searcher over ``hits``: rows of ``(chunk_id, title, distance, bm25)``.

    Rows with the same title are chunks of one document. A ``None`` distance or
    BM25 score keeps the row out of that index; when no row has a BM25 score the
    collection has no BM25 index at all. The passage of a chunk is
    ``"<name> <chunk_id>"``. Every chunk gets the same ``metadata``, if any, or
    what ``metadata(title)`` gives.
    """
    mapping, documents = {}, {}
    for chunk_id, title, _, _ in hits:
        path = f"{name}/documents/{title}.json"
        document = documents.setdefault(path, {"text": f"{name} {title}", "chunks": []})
        mapping[str(chunk_id)] = {
            "documentId": title,
            "documentUrl": f"https://example.com/{name}/{title}",
            "documentPath": path,
            "chunkNumber": len(document["chunks"]),
        }
        own = metadata(title) if callable(metadata) else metadata
        document["chunks"].append({"indexedData": f"{name} {chunk_id}",
                                   **({"metadata": own} if own else {})})
    files = {path: json.dumps(document) for path, document in documents.items()}
    files[f"{name}/indexes/index_document_mapping.json"] = json.dumps(mapping)

    faiss = sorted(((c, d) for c, _, d, _ in hits if d is not None), key=lambda h: h[1])
    bm25 = sorted(((c, -b) for c, _, _, b in hits if b is not None), key=lambda h: h[1])
    indexer = _RecordingHybrid(faiss, bm25) if bm25 or not hits else _RecordingFaissOnly(faiss)
    return cls(name, indexer, _FakeFiles(files), reranker=reranker)


def make_reranker(score):
    """The real reranker over a fake model; ``score(passage)`` is the model."""
    reranker = make_mock_reranker([])
    reranker.model.predict.side_effect = lambda pairs, **_: [score(text) for _, text in pairs]
    return reranker


def scored_pairs(reranker):
    """The ``(query, passage)`` pairs of every call to the model."""
    return [call.args[0] for call in reranker.model.predict.call_args_list]
