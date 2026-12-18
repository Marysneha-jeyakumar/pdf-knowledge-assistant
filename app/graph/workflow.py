
from langgraph.graph import (
    StateGraph,
    START,
    END
)

from app.graph.state import RAGState

from app.graph.rag_nodes import (
    make_retrieve_node,
    make_generate_answer_node
)


def build_rag_graph(
    retriever,
    answer_chain
):

    # 1. Initialize graph with our RAG state
    builder = StateGraph(RAGState)

    # 2. Create nodes with injected dependencies
    retrieve_node = make_retrieve_node(
        retriever
    )

    generate_node = make_generate_answer_node(
        answer_chain
    )

    # 3. Register nodes
    builder.add_node(
        "retrieve_documents",
        retrieve_node
    )

    builder.add_node(
        "generate_answer",
        generate_node
    )

    # 4. Connect nodes
    builder.add_edge(
        START,
        "retrieve_documents"
    )

    builder.add_edge(
        "retrieve_documents",
        "generate_answer"
    )

    builder.add_edge(
        "generate_answer",
        END
    )

    # 5. Compile graph
    graph = builder.compile()

    return graph
