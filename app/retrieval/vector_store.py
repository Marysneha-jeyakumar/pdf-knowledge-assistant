from hashlib import sha256

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR
)

from app.retrieval.embeddings import get_embedding_model


def create_document_id(document: Document) -> str:

    raw = (
        f"{document.metadata.get('source')}|"
        f"{document.metadata.get('page')}|"
        f"{document.metadata.get('start_index')}|"
        f"{document.page_content}"
    )

    return sha256(raw.encode("utf-8")).hexdigest()


def create_vector_store(
    documents: list[Document] | None = None
):

    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=get_embedding_model(),
        persist_directory=str(CHROMA_DIR)
    )

    if documents:

        ids = [
            create_document_id(document)
            for document in documents
        ]

        vector_store.add_documents(
            documents=documents,
            ids=ids
        )

    return vector_store