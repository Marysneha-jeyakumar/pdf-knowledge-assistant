
from typing import TypedDict, NotRequired

from langchain_core.documents import Document

from langgraph.graph import MessagesState

from app.rag.draft import Evidence


class AssistantState(TypedDict):

    question: str

    normalized_question: NotRequired[str]

    response: NotRequired[str]


class RAGState(MessagesState):

    # User input
    question: str

    # Conversation context
    resolved_question: NotRequired[str]

    last_topic: NotRequired[str]

    is_follow_up: NotRequired[bool]

    needs_clarification: NotRequired[bool]

    # Query understanding
    query_type: NotRequired[str]

    search_query: NotRequired[str]

    # Document retrieval
    documents: NotRequired[list[Document]]

    retrieved_count: NotRequired[int]

    # Reranking
    ranked_documents: NotRequired[list[Document]]

    # Relevance grading
    relevant_documents: NotRequired[list[Document]]

    relevance_score: NotRequired[float]

    is_relevant: NotRequired[bool]

    # Retry management
    retry_count: NotRequired[int]

    # Answer generation
    answer: NotRequired[str]

    evidence: NotRequired[list[Evidence]]

    # Evidence verification
    evidence_verified: NotRequired[bool]

    # Source references
    sources: NotRequired[list[dict]]
