import json
import logging

from contextlib import asynccontextmanager
from uuid import UUID

import anyio

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    UploadFile,
    File
)

from fastapi.responses import StreamingResponse

from app.core.config import LLM_PROVIDER

from app.retrieval.vector_store import create_vector_store

from app.graph.checkpointing import open_checkpointer

from app.rag.draft import build_draft_chain

from app.api.schemas import (
    ChatRequest,
    ChatResponse
)

from app.api.service import AssistantService


logger = logging.getLogger(__name__)


def encode_sse(event):

    return (
        f"event: {event['event']}\n"
        f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    )


async def sse_body(iterator):

    try:

        while True:

            event = await anyio.to_thread.run_sync(
                next,
                iterator,
                None
            )

            if event is None:
                break

            yield encode_sse(event)

    except HTTPException as error:

        yield encode_sse({
            "event": "error",
            "status_code": error.status_code,
            "message": error.detail
        })

    except Exception:

        logger.exception("Graph execution failed.")

        yield encode_sse({
            "event": "error",
            "message": "Graph execution failed."
        })

    finally:

        # Release resources on stream completion
        # or client disconnection.

        with anyio.CancelScope(shield=True):

            await anyio.to_thread.run_sync(
                iterator.close
            )


def create_app(service_factory=None):

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        # Allow offline dependency injection in tests.

        if service_factory is not None:

            app.state.assistant = service_factory()

            yield

            return

        print("[STARTUP] Initializing assistant...")

        vector_store = create_vector_store()

        draft_chain = build_draft_chain()

        with open_checkpointer() as checkpointer:

            app.state.assistant = AssistantService(
                vector_store,
                checkpointer,
                draft_chain
            )

            print("[STARTUP] Assistant ready.")

            yield

        print("[SHUTDOWN] Resources released.")


    app = FastAPI(
        title="PDF Knowledge Base Assistant",
        description=(
            "LangChain and LangGraph-powered "
            "document assistant."
        ),
        version="0.9.0",
        lifespan=lifespan
    )


    @app.get("/health")
    def health():

        return {
            "status": "healthy",
            "llm_provider": LLM_PROVIDER
        }


    @app.post("/documents/upload", status_code=201)
    def upload_document(
        request: Request,
        file: UploadFile = File(...)
    ):

        return request.app.state.assistant.upload_pdf(
            file
        )


    @app.post("/conversations", status_code=201)
    def create_conversation(request: Request):

        return (
            request.app.state.assistant
            .create_conversation()
        )


    @app.post(
        "/conversations/{conversation_id}/chat",
        response_model=ChatResponse
    )
    def chat(
        conversation_id: UUID,
        body: ChatRequest,
        request: Request
    ):

        return request.app.state.assistant.chat(
            conversation_id,
            body.action,
            body.text
        )


    @app.get(
        "/conversations/{conversation_id}/history"
    )
    def history(
        conversation_id: UUID,
        request: Request
    ):

        return (
            request.app.state.assistant
            .get_history(conversation_id)
        )


    @app.post(
        "/conversations/{conversation_id}/chat/stream"
    )
    async def stream_chat(
        conversation_id: UUID,
        body: ChatRequest,
        request: Request
    ):

        iterator = request.app.state.assistant.events(
            conversation_id,
            body.action,
            body.text
        )

        return StreamingResponse(
            sse_body(iterator),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )


    return app


app = create_app()