
import re

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from app.graph.state import RAGState

from app.rag.quality import (
    classify_query,
    tokenize,
    STOP_WORDS
)


FOLLOW_UP_PATTERN = re.compile(
    r"\b(it|its|they|them|their|those|these)\b"
    r"|^and\b"
    r"|^tell me more\b",
    re.IGNORECASE
)

FOLLOW_UP_STOP_WORDS = {
    "many", "much", "have", "has", "had",
    "more", "also", "them", "their", "its",
    "they", "those", "these", "again"
}


def prepare_turn_node(state: RAGState) -> dict:

    question = state["question"].strip()

    if not question:
        raise ValueError("Question cannot be empty")

    previous_topic = state.get("last_topic", "")

    query_type = classify_query(question)

    is_follow_up = (
        query_type == "document_question"
        and bool(FOLLOW_UP_PATTERN.search(question))
    )

    resolved_question = question

    needs_clarification = (
        is_follow_up and not previous_topic
    )

    if is_follow_up and previous_topic:

        words = re.findall(
            r"\b[a-zA-Z0-9]+\b",
            question.lower()
        )

        terms = [
            word for word in words
            if word not in STOP_WORDS
            and word not in FOLLOW_UP_STOP_WORDS
        ]

        resolved_question = (
            f"{previous_topic} {' '.join(terms)}"
        ).strip()

    print(f"[Memory] Previous topic: {previous_topic}")

    print(f"[Memory] Resolved query: {resolved_question}")

    return {
        "messages": [HumanMessage(content=question)],
        "resolved_question": resolved_question,
        "is_follow_up": is_follow_up,
        "needs_clarification": needs_clarification
    }


def remember_turn_node(state: RAGState) -> dict:

    last_topic = state.get("last_topic", "")

    if state.get("query_type") == "document_question":

        if not state.get("is_follow_up", False):

            if state.get("evidence_verified", False):

                last_topic = " ".join(
                    tokenize(state["search_query"])
                )

            else:
                last_topic = ""

    elif state.get("query_type") == "overview":

        last_topic = ""

    return {
        "messages": [
            AIMessage(content=state["answer"])
        ],
        "last_topic": last_topic
    }
