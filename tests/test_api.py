import pytest
import pymupdf

from fastapi.testclient import TestClient

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from langgraph.checkpoint.memory import InMemorySaver

from app.api.main import create_app
from app.api.service import AssistantService

from app.rag.draft import mock_draft


class FakeVectorStore:

    def __init__(self):

        self.documents = {
            "sample": Document(
                page_content=(
                    "SSL50 contains 50 classes."
                ),
                metadata={
                    "file_name": "sample.pdf",
                    "page": 8
                }
            )
        }


    def get(self, include=None):

        documents = list(
            self.documents.values()
        )

        return {
            "documents": [
                doc.page_content
                for doc in documents
            ],
            "metadatas": [
                doc.metadata
                for doc in documents
            ]
        }


    def as_retriever(self, **kwargs):

        return RunnableLambda(
            lambda query: list(
                self.documents.values()
            )
        )


    def add_documents(self, documents, ids):

        self.documents.update(
            zip(ids, documents)
        )

        return ids


    def delete(self, ids):

        for document_id in ids:

            self.documents.pop(
                document_id,
                None
            )


@pytest.fixture
def client(tmp_path, monkeypatch):

    monkeypatch.setenv(
        "LANGSMITH_TRACING",
        "false"
    )

    app = create_app(
        service_factory=lambda: AssistantService(
            vector_store=FakeVectorStore(),
            checkpointer=InMemorySaver(),
            draft_chain=RunnableLambda(mock_draft),
            pdf_dir=tmp_path
        )
    )

    with TestClient(app) as client:

        yield client


def create_conversation(client):

    response = client.post("/conversations")

    assert response.status_code == 201

    return response.json()["conversation_id"]


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200


def test_chat(client):

    conversation_id = create_conversation(client)

    response = client.post(
        f"/conversations/{conversation_id}/chat",
        json={
            "action": "ask",
            "text": "What is SSL50?"
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "completed"

    assert result["evidence_verified"] is True

    assert result["sources"]


def test_empty_question(client):

    conversation_id = create_conversation(client)

    response = client.post(
        f"/conversations/{conversation_id}/chat",
        json={
            "action": "ask",
            "text": ""
        }
    )

    assert response.status_code == 422


def test_conversation_isolation(client):

    first = create_conversation(client)

    second = create_conversation(client)

    client.post(
        f"/conversations/{first}/chat",
        json={
            "text": "What is SSL50?"
        }
    )

    history = client.get(
        f"/conversations/{first}/history"
    ).json()

    other_history = client.get(
        f"/conversations/{second}/history"
    ).json()

    assert len(history["messages"]) == 2

    assert other_history["messages"] == []


def test_interrupt_and_resume(client):

    conversation_id = create_conversation(client)

    url = f"/conversations/{conversation_id}/chat"

    paused = client.post(
        url,
        json={
            "text": "How many classes does it have?"
        }
    ).json()

    assert paused["status"] == "paused"

    assert paused["interrupts"]

    rejected = client.post(
        url,
        json={
            "action": "ask",
            "text": "A new question"
        }
    )

    assert rejected.status_code == 409

    resumed = client.post(
        url,
        json={
            "action": "resume",
            "text": "What is SSL50?"
        }
    ).json()

    assert resumed["status"] == "completed"

    assert resumed["evidence_verified"] is True


def test_streaming(client):

    conversation_id = create_conversation(client)

    with client.stream(
        "POST",
        f"/conversations/{conversation_id}/chat/stream",
        json={"text": "What is SSL50?"}
    ) as response:

        assert response.status_code == 200

        assert response.headers[
            "content-type"
        ].startswith("text/event-stream")

        body = "".join(response.iter_text())

        assert "event: node_started" in body

        assert "event: final" in body

        assert '"evidence_verified": true' in body


def test_invalid_pdf(client):

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "fake.pdf",
                b"not a pdf",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400


def test_pdf_upload(client):

    with pymupdf.open() as pdf:

        page = pdf.new_page()

        page.insert_text(
            (72, 72),
            "LangGraph supports checkpointing."
        )

        pdf_bytes = pdf.tobytes()

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "langgraph.pdf",
                pdf_bytes,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 201

    uploaded = response.json()

    assert uploaded["chunks"] > 0

    conversation_id = create_conversation(client)

    result = client.post(
        f"/conversations/{conversation_id}/chat",
        json={
            "text": "What is checkpointing?"
        }
    ).json()

    assert result["evidence_verified"] is True

    assert any(
        source["file_name"] == uploaded["file_name"]
        for source in result["sources"]
    )