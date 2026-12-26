#!/usr/bin/env python3
"""
Optimized multi-collection MCP adapter that explicitly shares the embedding model.
This saves ~180 MB RAM compared to running 3 separate MCP servers.

Each registered tool runs the shared search pipeline: knowledge-graph query
augmentation → searcher.search → response shaping → graph context enrichment.
The output shape matches knowledge_api_server.py /api/search.

Usage:
    uv run multi_collection_search_mcp_adapter.py \
        --collections my-confluence my-jira my-docs \
        --maxNumberOfChunks 50

Environment:
    HUGINN_TRACE_DEFAULT    "1"/"true"/"yes" to attach a per-search trace under
                            result.trace in the JSON tool result. Only enable when
                            an orchestrator (e.g. Muninn) strips the field before
                            the LLM sees it. main/core/search_trace.py describes
                            the trace.
    KNOWLEDGE_GRAPH_PATH    Optional graph JSON path; combined with --graphPaths
    JIRA_GRAPH_PATH         and any auto-detected *_llm_graph.json files in the
    LLM_GRAPH_PATH          private sub-repo dirs (huginn-{nav,jarvis}/scripts/...).
"""
import argparse
import logging

from mcp.server.fastmcp import FastMCP

from main.core.mcp_search_tool import build_search_tool_fn
from main.core.trace_store import TRACE_DEFAULT_ENV
from main.graph.graph_search_augmenter import GraphSearchAugmenter
from main.privacy.query_privacy import first_armed_registry
from main.runtime.knowledge_store import get_store
from main.runtime.stdio_search_args import add_search_tool_args
from main.utils.env import env_bool
from main.utils.logger import add_file_handler, route_handlers_to_stderr, setup_root_logger


setup_root_logger()

TRACE_DEFAULT = env_bool(TRACE_DEFAULT_ENV)


def register_collection_tools(mcp, searchers, augmenter, alias_registries=None, **tool_kwargs):
    """Register one MCP search tool per collection on the given FastMCP instance.

    ``alias_registries`` maps collection name -> AliasRegistry|None, so a
    privacy-aliased collection's tool de-aliases the query (see
    ``main/privacy/query_privacy.py``). Every tool also gets the *shared*
    registry — the first armed one across all served collections — because a
    real name typed at an out-of-scope collection's tool must not reach the log
    or the trace either.
    """
    registries = alias_registries or {}
    shared_registry = first_armed_registry(registries)
    for collection_name, searcher in searchers.items():
        tool_description = (
            f"Search in {collection_name} collection using vector search. "
            "Each document contains 'url' field - always include it in responses when citing information."
        )
        search_fn = build_search_tool_fn(
            searcher, collection_name, augmenter,
            alias_registry=registries.get(collection_name),
            shared_registry=shared_registry, **tool_kwargs)
        mcp.tool(name=f"search_{collection_name}", description=tool_description)(search_fn)


def _parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-collections", "--collections", required=True, nargs='+',
                    help="List of collection names (e.g., my-confluence my-jira)")
    add_search_tool_args(ap)
    return vars(ap.parse_args(argv))


def main():
    route_handlers_to_stderr()
    add_file_handler("huginn-multi-mcp.log")
    args = _parse_args()

    store = get_store()
    store.load_collections(
        args['collections'],
        faiss_index_name=args['index'],
        extra_graph_paths=args['graphPaths'],
        build_aux_indexes=False,
    )
    augmenter = GraphSearchAugmenter(store.graph)
    searchers = store.get_searchers()

    mcp = FastMCP("huginn-search")
    register_collection_tools(
        mcp,
        searchers,
        augmenter,
        alias_registries=store.get_alias_registries(),
        max_number_of_chunks=args['maxNumberOfChunks'],
        max_number_of_documents=args['maxNumberOfDocuments'],
        include_full_text=args['includeFullText'],
        trace_default=TRACE_DEFAULT,
    )
    logging.info(f"🚀 MCP server ready with {len(searchers)} collections (shared embedding model)")
    mcp.run(transport='stdio')


if __name__ == "__main__":
    main()
