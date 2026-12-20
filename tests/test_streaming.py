
import pytest

from langchain_core.documents import Document

from langchain_core.runnables import RunnableLambda

from app.graph.rag_workflow import build_rag_graph

from app.graph.streaming import stream_graph

from app.rag.draft import mock_draft


@pytest.fixture(autouse=True)
def disable_tracing(monkeypatch):

    monkeypatch.setenv(
        "LANGSMITH_TRACING",
        "false"
    )


class FakeRetriever:

    def __init__(self):

        self.calls = 0

    def invoke(self, question):

        self.calls += 1

        return [
            Document(
                page_content=(
                    "SSL50 contains 50 classes "
                    "for sign language recognition."
                ),
                metadata={
                    "file_name": "sample.pdf",
                    "page": 8
                }
            )
        ]


def test_streaming_events():

    retriever = FakeRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft)
    )

    events = list(
        stream_graph(
            graph,
            {"question": "What is SSL50?"}
        )
    )

    started_nodes = [
        event["node"]
        for event in events
        if event["event"] == "node_started"
    ]

    assert "retrieve_documents" in started_nodes

    assert "verify_answer" in started_nodes

    final = events[-1]

    assert final["event"] == "final"

    assert final["state"]["evidence_verified"] is True

    assert final["metrics"]["total_duration_ms"] >= 0

    assert retriever.calls == 1

    assert len(final["state"]["messages"]) == 2


def test_greeting_skips_retrieval():

    retriever = FakeRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft)
    )

    events = list(
        stream_graph(
            graph,
            {"question": "Hello"}
        )
    )

    assert events[-1]["state"]["query_type"] == "greeting"

    assert retriever.calls == 0


def test_streaming_retry_loop():

    retriever = FakeRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft)
    )

    events = list(
        stream_graph(
            graph,
            {"question": "What is quantum computing?"}
        )
    )

    completed_retrievals = [
        event
        for event in events
        if event["event"] == "node_finished"
        and event["node"] == "retrieve_documents"
    ]

    assert len(completed_retrievals) == 2

    assert events[-1]["state"]["retry_count"] == 1

    assert events[-1]["state"]["evidence_verified"] is False
