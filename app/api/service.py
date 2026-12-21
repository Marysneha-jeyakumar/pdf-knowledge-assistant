import logging
import re

from contextlib import contextmanager, closing
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import HTTPException

from langgraph.types import Command

from app.core.config import PDF_DIR, LLM_PROVIDER

from app.ingestion.pdf_loader import load_pdf

from app.ingestion.text_splitter import split_documents

from app.retrieval.vector_store import create_document_id

from app.retrieval.hybrid_retriever import HybridRetriever

from app.graph.rag_workflow import build_rag_graph

from app.graph.streaming import stream_graph


logger = logging.getLogger(__name__)

MAX_PDF_SIZE = 10 * 1024 * 1024


class AssistantService:

    def __init__(
        self,
        vector_store,
        checkpointer,
        draft_chain,
        pdf_dir=PDF_DIR
    ):

        self.vector_store = vector_store

        self.checkpointer = checkpointer

        self.draft_chain = draft_chain

        self.pdf_dir = Path(pdf_dir)

        self.lock = Lock()

        self.graph = self.build_graph()


    def build_graph(self):

        retriever = HybridRetriever(
            self.vector_store,
            k=8
        )

        return build_rag_graph(
            retriever,
            self.draft_chain,
            checkpointer=self.checkpointer,
            parallel_retrieval=True,
            human_clarification=True
        )


    @contextmanager
    def exclusive(self):

        acquired = self.lock.acquire(
            blocking=False
        )

        if not acquired:

            raise HTTPException(
                status_code=409,
                detail="Assistant is busy. Try again."
            )

        try:
            yield

        finally:
            self.lock.release()


    def make_config(self, conversation_id):

        return {
            "configurable": {
                "thread_id": str(conversation_id)
            },
            "run_name": "PDF Knowledge Assistant API",
            "tags": ["stage-09", LLM_PROVIDER]
        }


    def create_conversation(self):

        return {
            "conversation_id": str(uuid4()),
            "status": "ready"
        }


    def pending_interrupts(self, snapshot):

        return [
            item.value
            for task in snapshot.tasks
            for item in task.interrupts
        ]


    def prepare_graph_input(
        self,
        config,
        action,
        text
    ):

        snapshot = self.graph.get_state(config)

        pending = self.pending_interrupts(snapshot)

        # Resume human clarification

        if action == "resume":

            if not pending:

                raise HTTPException(
                    status_code=409,
                    detail="No pending clarification."
                )

            return Command(resume=text)


        # Recover from technical failure

        if action == "recover":

            if pending or not snapshot.next:

                raise HTTPException(
                    status_code=409,
                    detail="No recoverable execution."
                )

            return None


        # Start a new conversation turn

        if pending or snapshot.next:

            raise HTTPException(
                status_code=409,
                detail=(
                    "An unfinished workflow exists. "
                    "Resume or recover it first."
                )
            )

        return {"question": text}


    def events(
        self,
        conversation_id,
        action,
        text=None
    ):

        with self.exclusive():

            config = self.make_config(
                conversation_id
            )

            graph_input = self.prepare_graph_input(
                config,
                action,
                text
            )

            with closing(
                stream_graph(
                    self.graph,
                    graph_input,
                    config
                )
            ) as stream:

                for event in stream:

                    kind = event["event"]

                    if kind in ["final", "paused"]:

                        state = event["state"]

                        paused = kind == "paused"

                        result = {
                            "conversation_id": str(
                                conversation_id
                            ),
                            "status": (
                                "paused"
                                if paused
                                else "completed"
                            ),
                            "answer": (
                                None
                                if paused
                                else state.get("answer", "")
                            ),
                            "sources": (
                                []
                                if paused
                                else state.get("sources", [])
                            ),
                            "evidence_verified": (
                                False
                                if paused
                                else state.get(
                                    "evidence_verified",
                                    False
                                )
                            ),
                            "interrupts": event["interrupts"],
                            "metrics": event["metrics"],
                            "llm_provider": LLM_PROVIDER
                        }

                        yield {
                            "event": kind,
                            "result": result
                        }

                    elif kind in [
                        "node_started",
                        "node_finished",
                        "node_failed",
                        "state_update"
                    ]:

                        yield {
                            key: value
                            for key, value in event.items()
                            if key in (
                                "event",
                                "node",
                                "duration_ms",
                                "summary",
                                "error_type"
                            )
                        }


    def chat(
        self,
        conversation_id,
        action,
        text=None
    ):

        result = None

        with closing(
            self.events(
                conversation_id,
                action,
                text
            )
        ) as events:

            for event in events:

                if event["event"] in [
                    "final",
                    "paused"
                ]:

                    result = event["result"]

        if result is None:

            raise RuntimeError(
                "No final graph result."
            )

        return result


    def get_history(self, conversation_id):

        with self.exclusive():

            config = self.make_config(
                conversation_id
            )

            snapshot = self.graph.get_state(config)

            pending = self.pending_interrupts(
                snapshot
            )

            if pending:
                status = "paused"

            elif snapshot.next:
                status = "unfinished"

            else:
                status = "ready"

            messages = snapshot.values.get(
                "messages",
                []
            )

            return {
                "conversation_id": str(
                    conversation_id
                ),
                "status": status,
                "interrupts": pending,
                "messages": [
                    {
                        "role": (
                            "user"
                            if message.type == "human"
                            else "assistant"
                        ),
                        "content": message.content
                    }
                    for message in messages
                    if message.type in ["human", "ai"]
                ]
            }


    def upload_pdf(self, file):

        original_name = Path(
            (file.filename or "").replace("\\", "/")
        ).name

        if not original_name.lower().endswith(".pdf"):

            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported."
            )

        with self.exclusive():

            data = file.file.read(
                MAX_PDF_SIZE + 1
            )

            if len(data) > MAX_PDF_SIZE:

                raise HTTPException(
                    status_code=413,
                    detail="Maximum PDF size is 10 MB."
                )

            if b"%PDF-" not in data[:1024]:

                raise HTTPException(
                    status_code=400,
                    detail="Invalid PDF file."
                )

            safe_stem = re.sub(
                r"[^A-Za-z0-9_-]",
                "_",
                Path(original_name).stem
            )[:80] or "document"

            file_name = (
                f"{safe_stem}-"
                f"{uuid4().hex[:12]}.pdf"
            )

            self.pdf_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            file_path = self.pdf_dir / file_name

            file_path.write_bytes(data)

            try:

                documents = load_pdf(file_path)

                chunks = split_documents(documents)

            except Exception as error:

                file_path.unlink(missing_ok=True)

                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Unable to extract text from PDF."
                    )
                ) from error

            ids = [
                create_document_id(chunk)
                for chunk in chunks
            ]

            try:

                self.vector_store.add_documents(
                    documents=chunks,
                    ids=ids
                )

                # Refresh BM25 and the compiled graph

                self.graph = self.build_graph()

            except Exception as error:

                # Attempt to roll back this upload

                try:

                    self.vector_store.delete(ids=ids)

                    file_path.unlink(missing_ok=True)

                except Exception:

                    logger.exception(
                        "Upload rollback failed."
                    )

                raise HTTPException(
                    status_code=500,
                    detail="Document indexing failed."
                ) from error

            return {
                "status": "indexed",
                "original_name": original_name,
                "file_name": file_name,
                "text_pages": len(documents),
                "chunks": len(chunks)
            }