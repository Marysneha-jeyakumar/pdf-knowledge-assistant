
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.graph.rag_workflow import build_rag_graph
from app.rag.draft import mock_draft


class FakeRetriever:

    def __init__(self):

        self.calls = 0

    def invoke(self, question):

        self.calls += 1

        return [
            Document(
                page_content=(
                    "The SSL50 dataset is used for "
                    "sign language recognition."
                ),
                metadata={
                    "file_name": "sample.pdf",
                    "page": 8
                }
            )
        ]


def test_greeting():

    retriever = FakeRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft)
    )

    result = graph.invoke({
        "question": "Hello"
    })

    assert result["query_type"] == "greeting"

    assert retriever.calls == 0


def test_relevant_question():

    retriever = FakeRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft)
    )

    result = graph.invoke({
        "question": "What is SSL50?"
    })

    assert result["is_relevant"] is True

    assert result["evidence_verified"] is True

    assert result["retry_count"] == 0


def test_irrelevant_question():

    retriever = FakeRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft)
    )

    result = graph.invoke({
        "question": "What is quantum computing?"
    })

    assert result["retry_count"] == 1

    assert retriever.calls == 2

    assert result["sources"] == []

    assert result["evidence_verified"] is False


def test_invalid_evidence():

    retriever = FakeRetriever()

    def invalid_draft(inputs):

        return {
            "answer": "Unsupported answer",
            "evidence": [{
                "file_name": "sample.pdf",
                "page": 999,
                "text": "Invented information"
            }]
        }

    graph = build_rag_graph(
        retriever,
        RunnableLambda(invalid_draft)
    )

    result = graph.invoke({
        "question": "What is SSL50?"
    })

    assert result["evidence_verified"] is False

    assert result["sources"] == []
