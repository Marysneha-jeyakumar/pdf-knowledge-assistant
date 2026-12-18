
from collections import defaultdict
from hashlib import sha256

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from app.rag.quality import tokenize
from app.retrieval.retriever import get_retriever


def document_key(document: Document) -> str:

    raw = (
        f"{document.metadata.get('source')}|"
        f"{document.metadata.get('page')}|"
        f"{document.metadata.get('start_index')}|"
        f"{document.page_content}"
    )

    return sha256(raw.encode("utf-8")).hexdigest()


def reciprocal_rank_fusion(
    rankings: list[list[Document]],
    k: int = 60
) -> list[Document]:

    scores = defaultdict(float)

    documents = {}

    for ranking in rankings:

        for rank, document in enumerate(ranking, start=1):

            key = document_key(document)

            documents[key] = document

            scores[key] += 1 / (k + rank)

    sorted_keys = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        documents[key]
        for key in sorted_keys
    ]


class HybridRetriever:

    def __init__(self, vector_store, k: int = 8):

        self.k = k

        # Existing semantic retriever
        self.semantic_retriever = get_retriever(
            vector_store,
            k=k
        )

        # Load indexed chunks for keyword search
        records = vector_store.get(
            include=["documents", "metadatas"]
        )

        contents = records["documents"] or []
        metadatas = records["metadatas"] or []

        self.documents = [
            Document(
                page_content=content,
                metadata=metadata or {}
            )
            for content, metadata in zip(
                contents,
                metadatas
            )
        ]

        self.tokenized_documents = [
            tokenize(document.page_content)
            for document in self.documents
        ]

        self.bm25 = (
            BM25Okapi(self.tokenized_documents)
            if self.documents and any(self.tokenized_documents)
            else None
        )


    def keyword_search(self, query: str) -> list[Document]:

        tokens = tokenize(query)

        if not tokens or self.bm25 is None:
            return []

        scores = self.bm25.get_scores(tokens)

        query_words = set(tokens)

        matching_indices = [
            index
            for index, words in enumerate(self.tokenized_documents)
            if query_words.intersection(words)
        ]

        ranked_indices = sorted(
            matching_indices,
            key=lambda index: scores[index],
            reverse=True
        )

        return [
            self.documents[index]
            for index in ranked_indices[:self.k]
        ]


    def invoke(self, query: str) -> list[Document]:

        # Step 1: Semantic retrieval
        semantic_results = self.semantic_retriever.invoke(
            query
        )

        # Step 2: BM25 keyword retrieval
        keyword_results = self.keyword_search(query)

        print(
            f"[Hybrid] Semantic results: {len(semantic_results)}"
        )

        print(
            f"[Hybrid] Keyword results: {len(keyword_results)}"
        )

        # Step 3: Combine ranked results
        fused_results = reciprocal_rank_fusion([
            semantic_results,
            keyword_results
        ])

        final_results = fused_results[:self.k]

        print(
            f"[Hybrid] Fused results: {len(final_results)}"
        )

        return final_results
