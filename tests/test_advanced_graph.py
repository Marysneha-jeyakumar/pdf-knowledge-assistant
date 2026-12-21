
import pytest

from langchain_core.documents import Document

from langchain_core.runnables import RunnableLambda

from langgraph.checkpoint.memory import InMemorySaver

from langgraph.types import Command

from app.graph.subgraphs.retrieval import (
    build_retrieval_subgraph
)

from app.graph.rag_workflow import build_rag_graph

from app.graph.streaming import stream_graph

from app.rag.draft import mock_draft


@pytest.fixture(autouse=True)
def disable_tracing(monkeypatch):

    monkeypatch.setenv(
        "LANGSMITH_TRACING",
        "false"
    )


DOC_A = Document(
    page_content="SSL50 contains 50 classes.",
    metadata={
        "file_name": "sample.pdf",
        "page": 8
    }
)

DOC_B = Document(
    page_content="Sign language recognition.",
    metadata={
        "file_name": "sample.pdf",
        "page": 4
    }
)

DOC_C = Document(
    page_content="SSL50 dataset information.",
    metadata={
        "file_name": "sample.pdf",
        "page": 9
    }
)


class FakeSemanticRetriever:

    def __init__(self, failures=0):

        self.calls = 0

        self.failures = failures

    def invoke(self, query):

        self.calls += 1

        if self.calls <= self.failures:

            raise TimeoutError(
                "Simulated temporary failure"
            )

        return [DOC_A, DOC_B]


class FakeHybridRetriever:

    def __init__(self, failures=0):

        self.k = 8

        self.semantic_retriever = (
            FakeSemanticRetriever(failures)
        )

        self.keyword_calls = 0

    def keyword_search(self, query):

        self.keyword_calls += 1

        return [DOC_A, DOC_C]


def test_parallel_retrieval():

    retriever = FakeHybridRetriever()

    graph = build_retrieval_subgraph(
        retriever
    )

    result = graph.invoke({
        "search_query": "SSL50"
    })

    assert retriever.semantic_retriever.calls == 1

    assert retriever.keyword_calls == 1

    # DOC_A occurs in both branches but is
    # deduplicated by reciprocal rank fusion.

    assert result["retrieved_count"] == 3

    assert result["documents"][0].page_content == (
        DOC_A.page_content
    )


def test_automatic_retry():

    retriever = FakeHybridRetriever(
        failures=1
    )

    graph = build_retrieval_subgraph(
        retriever
    )

    result = graph.invoke({
        "search_query": "SSL50"
    })

    assert retriever.semantic_retriever.calls == 2

    assert retriever.keyword_calls == 1

    assert result["retrieved_count"] == 3


def test_retry_limit():

    retriever = FakeHybridRetriever(
        failures=10
    )

    graph = build_retrieval_subgraph(
        retriever
    )

    with pytest.raises(TimeoutError):

        graph.invoke({
            "search_query": "SSL50"
        })

    assert retriever.semantic_retriever.calls == 3


def test_human_clarification():

    retriever = FakeHybridRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft),
        checkpointer=InMemorySaver(),
        parallel_retrieval=True,
        human_clarification=True
    )

    config = {
        "configurable": {
            "thread_id": "clarification_test"
        }
    }

    initial = graph.invoke(
        {
            "question": "How many classes does it have?"
        },
        config=config,
        version="v2"
    )

    assert initial.interrupts

    assert retriever.semantic_retriever.calls == 0

    resumed = graph.invoke(
        Command(
            resume="What is SSL50?"
        ),
        config=config,
        version="v2"
    )

    assert not resumed.interrupts

    assert resumed.value["evidence_verified"] is True

    assert retriever.semantic_retriever.calls == 1


def test_streaming_interrupt():

    retriever = FakeHybridRetriever()

    graph = build_rag_graph(
        retriever,
        RunnableLambda(mock_draft),
        checkpointer=InMemorySaver(),
        parallel_retrieval=True,
        human_clarification=True
    )

    config = {
        "configurable": {
            "thread_id": "stream_test"
        }
    }

    events = list(
        stream_graph(
            graph,
            {
                "question": "How many classes does it have?"
            },
            config
        )
    )

    assert events[-1]["event"] == "paused"

    resumed_events = list(
        stream_graph(
            graph,
            Command(resume="What is SSL50?"),
            config
        )
    )

    assert resumed_events[-1]["event"] == "final"

    assert (
        resumed_events[-1]["state"]["evidence_verified"]
        is True
    )
