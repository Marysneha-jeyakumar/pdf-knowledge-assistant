
from langgraph.graph import StateGraph, START, END

from app.graph.state import RAGState

from app.graph.memory import (
    prepare_turn_node,
    remember_turn_node
)

from app.graph.observability import instrument_node

from app.graph.rag_nodes import (
    classify_query_node,
    route_after_classification,
    direct_response_node,
    make_retrieve_node,
    rerank_documents_node,
    grade_documents_node,
    route_after_grading,
    rewrite_query_node,
    make_generate_answer_node,
    verify_answer_node,
    route_after_verification,
    fallback_answer_node
)


def build_rag_graph(
    retriever,
    draft_chain,
    checkpointer=None
):

    builder = StateGraph(RAGState)

    # Reusable instrumented node registration
    def register(name, function):

        builder.add_node(
            name,
            instrument_node(name, function)
        )

    # Register conversation nodes
    register(
        "prepare_turn",
        prepare_turn_node
    )

    register(
        "remember_turn",
        remember_turn_node
    )

    # Register RAG nodes
    register(
        "classify_query",
        classify_query_node
    )

    register(
        "direct_response",
        direct_response_node
    )

    register(
        "retrieve_documents",
        make_retrieve_node(retriever)
    )

    register(
        "rerank_documents",
        rerank_documents_node
    )

    register(
        "grade_documents",
        grade_documents_node
    )

    register(
        "rewrite_query",
        rewrite_query_node
    )

    register(
        "generate_answer",
        make_generate_answer_node(draft_chain)
    )

    register(
        "verify_answer",
        verify_answer_node
    )

    register(
        "fallback_answer",
        fallback_answer_node
    )

    # Entry point
    builder.add_edge(
        START,
        "prepare_turn"
    )

    builder.add_edge(
        "prepare_turn",
        "classify_query"
    )

    # Classification routing
    builder.add_conditional_edges(
        "classify_query",
        route_after_classification,
        {
            "direct_response": "direct_response",
            "retrieve_documents": "retrieve_documents"
        }
    )

    builder.add_edge(
        "direct_response",
        "remember_turn"
    )

    # Retrieval pipeline
    builder.add_edge(
        "retrieve_documents",
        "rerank_documents"
    )

    builder.add_edge(
        "rerank_documents",
        "grade_documents"
    )

    # Relevance routing
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "fallback_answer": "fallback_answer"
        }
    )

    # Retry loop
    builder.add_edge(
        "rewrite_query",
        "retrieve_documents"
    )

    # Answer verification
    builder.add_edge(
        "generate_answer",
        "verify_answer"
    )

    builder.add_conditional_edges(
        "verify_answer",
        route_after_verification,
        {
            "complete": "remember_turn",
            "fallback_answer": "fallback_answer"
        }
    )

    builder.add_edge(
        "fallback_answer",
        "remember_turn"
    )

    builder.add_edge(
        "remember_turn",
        END
    )

    return builder.compile(
        checkpointer=checkpointer
    )
