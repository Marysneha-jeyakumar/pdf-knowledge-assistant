
from typing import TypedDict, Annotated

from operator import add

from langchain_core.documents import Document

from langgraph.graph import StateGraph, START, END

from langgraph.types import RetryPolicy

from app.graph.observability import instrument_node

from app.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion
)


class RetrievalInput(TypedDict):

    search_query: str


class RetrievalOutput(TypedDict):

    documents: list[Document]

    retrieved_count: int


class RetrievalState(RetrievalInput, total=False):

    semantic_results: list[Document]

    keyword_results: list[Document]

    completed_branches: Annotated[list[str], add]

    documents: list[Document]

    retrieved_count: int


def build_retrieval_subgraph(retriever):

    def semantic_search(state: RetrievalState):

        query = state["search_query"]

        documents = retriever.semantic_retriever.invoke(
            query
        )

        return {
            "semantic_results": documents,
            "completed_branches": ["semantic"]
        }


    def keyword_search(state: RetrievalState):

        query = state["search_query"]

        documents = retriever.keyword_search(query)

        return {
            "keyword_results": documents,
            "completed_branches": ["keyword"]
        }


    def fuse_results(state: RetrievalState):

        completed = set(
            state.get("completed_branches", [])
        )

        if completed != {"semantic", "keyword"}:

            raise RuntimeError(
                "Both retrieval branches must complete."
            )

        documents = reciprocal_rank_fusion([
            state.get("semantic_results", []),
            state.get("keyword_results", [])
        ])

        documents = documents[:retriever.k]

        return {
            "documents": documents,
            "retrieved_count": len(documents)
        }


    builder = StateGraph(
        RetrievalState,
        input_schema=RetrievalInput,
        output_schema=RetrievalOutput
    )

    # Retry temporary semantic retrieval failures

    retry_policy = RetryPolicy(
        max_attempts=3,
        initial_interval=0.2,
        backoff_factor=2.0,
        jitter=False,
        retry_on=(
            TimeoutError,
            ConnectionError
        )
    )

    builder.add_node(
        "semantic_search",
        instrument_node(
            "semantic_search",
            semantic_search
        ),
        retry_policy=retry_policy
    )

    builder.add_node(
        "keyword_search",
        instrument_node(
            "keyword_search",
            keyword_search
        )
    )

    builder.add_node(
        "fuse_results",
        instrument_node(
            "fuse_results",
            fuse_results
        )
    )

    # Fan-out: start both retrieval branches

    builder.add_edge(
        START,
        "semantic_search"
    )

    builder.add_edge(
        START,
        "keyword_search"
    )

    # Fan-in: wait for BOTH branches

    builder.add_edge(
        ["semantic_search", "keyword_search"],
        "fuse_results"
    )

    builder.add_edge(
        "fuse_results",
        END
    )

    return builder.compile()
