
from langchain_core.documents import Document

from langchain_core.runnables import RunnableLambda

from langgraph.checkpoint.sqlite import SqliteSaver

from app.graph.rag_workflow import build_rag_graph

from app.rag.draft import mock_draft


class FakeRetriever:

    def __init__(self, fail=False):

        self.fail = fail

    def invoke(self, question):

        if self.fail:
            raise RuntimeError("Simulated retrieval failure")

        return [
            Document(
                page_content=(
                    "The SSL50 dataset contains 50 classes "
                    "for sign language recognition."
                ),
                metadata={
                    "file_name": "sample.pdf",
                    "page": 8
                }
            )
        ]


def test_persistence_after_restart(tmp_path):

    db_path = str(
        tmp_path / "test_checkpoints.sqlite"
    )

    config = {
        "configurable": {
            "thread_id": "test_conversation"
        }
    }

    # First application instance
    with SqliteSaver.from_conn_string(
        db_path
    ) as checkpointer:

        graph = build_rag_graph(
            FakeRetriever(),
            RunnableLambda(mock_draft),
            checkpointer=checkpointer
        )

        result = graph.invoke(
            {"question": "What is SSL50 dataset?"},
            config=config
        )

        assert result["evidence_verified"] is True

    # Previous connection is now closed

    # Simulate restarting the application
    with SqliteSaver.from_conn_string(
        db_path
    ) as checkpointer:

        graph = build_rag_graph(
            FakeRetriever(),
            RunnableLambda(mock_draft),
            checkpointer=checkpointer
        )

        snapshot = graph.get_state(config)

        assert len(snapshot.values["messages"]) == 2

        assert "ssl50" in snapshot.values["last_topic"]

        result = graph.invoke(
            {"question": "How many classes does it have?"},
            config=config
        )

        assert result["is_follow_up"] is True

        assert "ssl50" in result["search_query"]

        assert len(result["messages"]) == 4

        # Verify separate conversation isolation
        other_config = {
            "configurable": {
                "thread_id": "another_conversation"
            }
        }

        other_state = graph.get_state(other_config)

        assert not other_state.values.get("messages")


def test_checkpoint_recovery(tmp_path):

    import pytest

    db_path = str(tmp_path / "recovery.sqlite")

    config = {
        "configurable": {
            "thread_id": "recovery_test"
        }
    }

    # Simulate a failure
    with SqliteSaver.from_conn_string(
        db_path
    ) as checkpointer:

        graph = build_rag_graph(
            FakeRetriever(fail=True),
            RunnableLambda(mock_draft),
            checkpointer=checkpointer
        )

        with pytest.raises(RuntimeError):

            graph.invoke(
                {"question": "What is SSL50?"},
                config=config
            )

    # Restart with a working retriever
    with SqliteSaver.from_conn_string(
        db_path
    ) as checkpointer:

        graph = build_rag_graph(
            FakeRetriever(),
            RunnableLambda(mock_draft),
            checkpointer=checkpointer
        )

        snapshot = graph.get_state(config)

        assert snapshot.next

        # Resume unfinished execution
        result = graph.invoke(
            None,
            config=config
        )

        assert result["evidence_verified"] is True

        assert len(result["messages"]) == 2

        assert graph.get_state(config).next == ()
