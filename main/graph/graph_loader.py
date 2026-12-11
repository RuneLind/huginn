"""Default discovery of knowledge graph JSON files.

Centralizes the env-var + auto-glob convention used by both the HTTP API server
and the multi-collection MCP adapter so they pick up the same set of graphs
without re-implementing the resolution.
"""
import glob
import json
import logging
import os
from pathlib import Path

from main.graph.knowledge_graph import KnowledgeGraph


logger = logging.getLogger(__name__)


_ENV_PATH_VARS = ("KNOWLEDGE_GRAPH_PATH", "JIRA_GRAPH_PATH", "LLM_GRAPH_PATH")
# Private sub-repos each ship a scripts/knowledge_graph dir; the local repo has
# its own. No private sub-repo name lives in this public repo — they are
# globbed, mirroring indexing_schedule.py's huginn-* routing discovery.
_PRIVATE_SUBREPO_GLOB = "huginn-*/scripts/knowledge_graph"
_LOCAL_GRAPH_DIR = "./scripts/knowledge_graph"


def _discover_auto_glob_dirs():
    """Sub-repo graph dirs (sorted) followed by the local scripts dir.

    ``sorted()`` keeps graph load order deterministic across machines (raw glob
    order is filesystem-dependent). Output routing does not depend on it:
    ``resolve_graph_output_path`` refuses a collection claimed by two dirs.
    """
    return tuple(sorted(glob.glob(_PRIVATE_SUBREPO_GLOB))) + (_LOCAL_GRAPH_DIR,)


_AUTO_GLOB_DIRS = _discover_auto_glob_dirs()
_AUTO_GLOB_PATTERN = "*_llm_graph.json"
_ROUTING_CONFIG_NAME = "graph_routing.json"


def discover_graph_paths(extra_paths=None):
    """Resolve graph JSON paths from env vars, auto-glob dirs, and caller-supplied extras.

    Order: env vars in declaration order, then auto-globbed LLM graphs from the
    private sub-repos and local scripts dir, then any ``extra_paths``.
    Non-existent paths are skipped silently. Duplicates removed, order preserved.
    """
    paths: list[Path] = []

    def _add(p: Path):
        if p not in paths:
            paths.append(p)

    for env_var in _ENV_PATH_VARS:
        raw = os.environ.get(env_var, "")
        if not raw:
            continue
        p = Path(raw)
        if p.exists():
            _add(p)
        else:
            # An explicitly-set env path that doesn't resolve is almost always a
            # misconfiguration — surface it rather than silently disabling the
            # graph it was meant to load (mirrors the extra_paths handling below).
            logger.warning(f"{env_var} is set but path does not exist, skipping: {raw}")

    for search_dir in _AUTO_GLOB_DIRS:
        for p in Path(search_dir).glob(_AUTO_GLOB_PATTERN):
            _add(p)

    for raw in extra_paths or ():
        p = Path(raw)
        if p.exists():
            _add(p)
        else:
            logger.warning(f"Knowledge graph path not found, skipping: {raw}")

    return paths


def resolve_graph_output_path(collection, output=None, filename=None):
    """Resolve where a collection's graph extraction output belongs.

    Precedence:
      1. An explicit ``output`` (the ``--output`` flag) always wins.
      2. Otherwise a ``graph_routing.json`` discovered in one of the auto-glob
         dirs (the same private sub-repo dirs graph JSONs load from). A routing
         file either lists ``collection`` under ``"collections"`` — output then
         goes to that dir — or is marked ``"default": true`` to claim any
         collection no other file lists. Two files listing the collection, or
         (for an unlisted one) two ``"default": true`` files, raise ``ValueError``.
      3. Otherwise raise ``ValueError`` — the caller must pass ``--output``.

    ``filename`` overrides the default ``<collection>_llm_graph.json`` output
    name (e.g. the Jira extractor writes ``jira_graph.json``).

    Keeping collection ownership in the private routing files means no private
    collection names live in this public repo.
    """
    if output:
        return Path(output)
    filename = filename or f"{collection}_llm_graph.json"

    listed_dirs, default_dirs = [], []
    for search_dir in _AUTO_GLOB_DIRS:
        routing_path = Path(search_dir) / _ROUTING_CONFIG_NAME
        if not routing_path.exists():
            continue
        try:
            cfg = json.loads(routing_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning(f"Ignoring unreadable routing config {routing_path}: {e}")
            continue
        if collection in cfg.get("collections", []):
            listed_dirs.append(Path(search_dir))
        elif cfg.get("default"):
            default_dirs.append(Path(search_dir))

    # Two claims are refused, never resolved by sort order: a git worktree of a
    # sub-repo (huginn-sub-wt/) carries a copy of its routing file and sorts
    # before it, so first-wins silently moved output and cache into the worktree.
    for claims, kind in ((listed_dirs, f"list '{collection}'"),
                         (default_dirs, 'claim "default": true')):
        if len(claims) > 1:
            raise ValueError(
                f"{len(claims)} {_ROUTING_CONFIG_NAME} files {kind}: "
                + ", ".join(str(d) for d in claims)
                + ". Pass --output <path>, or remove the extra routing file "
                "(a git worktree of a sub-repo carries a copy)."
            )
        if claims:
            return claims[0] / filename

    raise ValueError(
        f"No output routing for collection '{collection}'. Pass --output <path>, "
        f"or list '{collection}' in a {_ROUTING_CONFIG_NAME} in one of: "
        + ", ".join(_AUTO_GLOB_DIRS)
    )


def get_collection_manifest(base_path, collection):
    """Read a collection's ``manifest.json``; ``None`` when missing or unreadable."""
    manifest_path = Path(base_path) / collection / "manifest.json"
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def check_graph_staleness(graphs, data_path):
    """Warn when a stamped graph diverges from its indexed collection.

    ``graphs`` is an iterable of ``(path, parsed_graph_dict)`` pairs — the
    caller parses each graph file once and shares the data with the
    ``KnowledgeGraph`` construction, so no file is read twice per (re)load.

    A graph produced by the extractor carries a ``source_stamp`` describing the
    collection it was built from. Here we compare it against the collection's
    current ``manifest.json``: ``document_count`` vs ``numberOfDocuments`` and
    ``last_modified_document_time`` vs ``lastModifiedDocumentTime``. The latter
    only moves on real content change — ``updatedTime`` is deliberately NOT
    compared, since it is rewritten on every (no-op) reindex run and would warn
    permanently. Unstamped graphs (older extractions) and collections without a
    readable manifest are skipped silently, so a fresh clone or a legacy graph
    never warns. This is a signal only — nothing rebuilds.
    """
    for path, data in graphs:
        stamp = data.get("source_stamp")
        if not isinstance(stamp, dict):
            continue
        collection = stamp.get("collection")
        if not collection:
            continue
        manifest = get_collection_manifest(data_path, collection)
        if manifest is None:
            continue

        reasons = []
        stamp_count = stamp.get("document_count")
        cur_count = manifest.get("numberOfDocuments")
        # str() both sides: a stamp edited by hand (or an int-vs-string manifest)
        # must not warn forever on a type mismatch alone.
        if stamp_count is not None and cur_count is not None and str(stamp_count) != str(cur_count):
            reasons.append(f"document_count {stamp_count} → {cur_count}")
        stamp_modified = stamp.get("last_modified_document_time")
        cur_modified = manifest.get("lastModifiedDocumentTime")
        if stamp_modified and cur_modified and str(stamp_modified) != str(cur_modified):
            reasons.append(f"documents changed ({stamp_modified} → {cur_modified})")

        if reasons:
            logger.warning(
                f"Knowledge graph '{Path(path).name}' may be stale relative to "
                f"collection '{collection}': {'; '.join(reasons)}. "
                f"Re-run entity extraction to refresh it."
            )


def load_default_knowledge_graph(extra_paths=None, data_path=None):
    """Load and return a ``KnowledgeGraph`` from the default discovery sources.

    Returns ``None`` (and logs an info line) when no graph paths resolve. When
    ``data_path`` is given, stamped graphs are checked against their collection
    manifests and a warning is logged on divergence. Each graph file is parsed
    once and shared between the staleness check and the graph construction.
    """
    paths = discover_graph_paths(extra_paths)
    if not paths:
        logger.info("No knowledge graph found — graph features disabled")
        return None
    # Parse errors propagate, same as KnowledgeGraph(paths) did before.
    graphs = [(path, json.loads(Path(path).read_text(encoding="utf-8"))) for path in paths]
    if data_path:
        check_graph_staleness(graphs, data_path)
    # Pass (path, data) pairs, not bare dicts: the path is where the graph's
    # provenance comes from, and KnowledgeGraph needs it to keep a multi-hop walk
    # inside one corpus when several graph files are merged into one graph.
    graph = KnowledgeGraph(graphs)
    logger.info(
        f"Knowledge graph loaded from {len(paths)} file(s): "
        f"{graph.node_count()} nodes, {graph.edge_count()} edges"
    )
    return graph
