
from langgraph.checkpoint.memory import InMemorySaver

from langchain_core.documents import Document

from langchain_core.runnables import RunnableLambda

from app.graph.rag_workflow import build_rag_graph

from app.rag.draft import mock_draft


class FakeRetriever:

    def __init__(self):

        self.queries = []

    def invoke(self, query):

        self.queries.append(query)

        return [
            Document(
                page_content=(
                    "The SSL50 dataset contains "
                    "50 classes for sign language recognition."
                ),
                metadata={
                    "file_name": "sample.pdf",
                    "page": 8
                }
            )
        ]


def create_test_graph():

    retriever = FakeRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft),
        checkpointer=InMemorySaver()
    )

    return graph, retriever


def test_conversation_history():

    graph, retriever = create_test_graph()

    config = {
        "configurable": {
            "thread_id": "test-conversation"
        }
    }

    graph.invoke(
        {"question": "What is SSL50?"},
        config=config
    )

    result = graph.invoke(
        {"question": "How many classes does it have?"},
        config=config
    )

    assert result["is_follow_up"] is True

    assert "ssl50" in result["resolved_question"]

    assert len(result["messages"]) == 4

    assert result["evidence_verified"] is True


def test_conversation_isolation():

    graph, retriever = create_test_graph()

    config_a = {
        "configurable": {
            "thread_id": "conversation-a"
        }
    }

    config_b = {
        "configurable": {
            "thread_id": "conversation-b"
        }
    }

    graph.invoke(
        {"question": "What is SSL50?"},
        config=config_a
    )

    result = graph.invoke(
        {"question": "How many classes does it have?"},
        config=config_b
    )

    assert result["query_type"] == "clarification"

    assert result["last_topic"] == ""

    assert len(result["messages"]) == 2

    assert len(retriever.queries) == 1


def test_temporary_state_reset():

    graph, retriever = create_test_graph()

    config = {
        "configurable": {
            "thread_id": "reset-test"
        }
    }

    first = graph.invoke(
        {"question": "What is quantum computing?"},
        config=config
    )

    assert first["retry_count"] == 1

    second = graph.invoke(
        {"question": "What is SSL50?"},
        config=config
    )

    assert second["retry_count"] == 0

    assert second["is_relevant"] is True

    assert len(second["messages"]) == 4
