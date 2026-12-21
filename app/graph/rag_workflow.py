
from langgraph.graph import StateGraph, START, END

from app.graph.state import RAGState

from app.graph.memory import (
    prepare_turn_node,
    remember_turn_node
)

from app.graph.observability import instrument_node

from app.graph.human_review import (
    clarify_question_node
)

from app.graph.subgraphs.retrieval import (
    build_retrieval_subgraph
)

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
    checkpointer=None,
    *,
    parallel_retrieval=False,
    human_clarification=False
):

    if human_clarification and checkpointer is None:

        raise ValueError(
            "Human clarification requires a checkpointer."
        )

    builder = StateGraph(RAGState)

    def register(name, function):

        builder.add_node(
            name,
            instrument_node(name, function)
        )

    # Conversation nodes

    register(
        "prepare_turn",
        prepare_turn_node
    )

    register(
        "remember_turn",
        remember_turn_node
    )

    # Classification

    register(
        "classify_query",
        classify_query_node
    )

    register(
        "direct_response",
        direct_response_node
    )

    # Choose retrieval implementation

    if parallel_retrieval:

        retrieval_graph = build_retrieval_subgraph(
            retriever
        )

        builder.add_node(
            "retrieve_documents",
            retrieval_graph
        )

    else:

        register(
            "retrieve_documents",
            make_retrieve_node(retriever)
        )

    # Existing RAG nodes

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

    # Human-in-the-loop clarification

    if human_clarification:

        builder.add_node(
            "clarify_question",
            clarify_question_node
        )

    # Classification routing

    def classify_route(state):

        if (
            human_clarification
            and state.get("query_type") == "clarification"
        ):

            return "clarify_question"

        return route_after_classification(state)

    routes = {
        "direct_response": "direct_response",
        "retrieve_documents": "retrieve_documents"
    }

    if human_clarification:

        routes["clarify_question"] = "clarify_question"

    # Graph connections

    builder.add_edge(
        START,
        "prepare_turn"
    )

    builder.add_edge(
        "prepare_turn",
        "classify_query"
    )

    builder.add_conditional_edges(
        "classify_query",
        classify_route,
        routes
    )

    builder.add_edge(
        "direct_response",
        "remember_turn"
    )

    builder.add_edge(
        "retrieve_documents",
        "rerank_documents"
    )

    builder.add_edge(
        "rerank_documents",
        "grade_documents"
    )

    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "fallback_answer": "fallback_answer"
        }
    )

    builder.add_edge(
        "rewrite_query",
        "retrieve_documents"
    )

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
