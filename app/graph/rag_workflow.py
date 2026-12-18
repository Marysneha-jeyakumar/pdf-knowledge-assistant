
from langgraph.graph import StateGraph, START, END

from app.graph.state import RAGState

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


def build_rag_graph(retriever, draft_chain):

    builder = StateGraph(RAGState)

    # Register nodes

    builder.add_node(
        "classify_query",
        classify_query_node
    )

    builder.add_node(
        "direct_response",
        direct_response_node
    )

    builder.add_node(
        "retrieve_documents",
        make_retrieve_node(retriever)
    )

    builder.add_node(
        "rerank_documents",
        rerank_documents_node
    )

    builder.add_node(
        "grade_documents",
        grade_documents_node
    )

    builder.add_node(
        "rewrite_query",
        rewrite_query_node
    )

    builder.add_node(
        "generate_answer",
        make_generate_answer_node(draft_chain)
    )

    builder.add_node(
        "verify_answer",
        verify_answer_node
    )

    builder.add_node(
        "fallback_answer",
        fallback_answer_node
    )

    # Entry point

    builder.add_edge(
        START,
        "classify_query"
    )

    # Decision 1 - Does the query require retrieval?

    builder.add_conditional_edges(
        "classify_query",
        route_after_classification,
        {
            "direct_response": "direct_response",
            "retrieve_documents": "retrieve_documents"
        }
    )

    builder.add_edge("direct_response", END)

    # Retrieval pipeline

    builder.add_edge(
        "retrieve_documents",
        "rerank_documents"
    )

    builder.add_edge(
        "rerank_documents",
        "grade_documents"
    )

    # Decision 2 - Are the documents relevant?

    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "fallback_answer": "fallback_answer"
        }
    )

    # Retrieval retry loop

    builder.add_edge(
        "rewrite_query",
        "retrieve_documents"
    )

    # Answer verification

    builder.add_edge(
        "generate_answer",
        "verify_answer"
    )

    # Decision 3 - Is the supporting evidence valid?

    builder.add_conditional_edges(
        "verify_answer",
        route_after_verification,
        {
            "complete": END,
            "fallback_answer": "fallback_answer"
        }
    )

    builder.add_edge("fallback_answer", END)

    return builder.compile()
