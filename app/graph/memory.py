
import re

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from app.graph.state import RAGState

from app.rag.quality import (
    classify_query,
    tokenize
)


FOLLOW_UP_WORDS = {
    "it", "its", "they", "them", "their",
    "these", "those", "many", "much",
    "have", "has", "had", "more",
    "also", "again", "same"
}


def detect_follow_up(question: str) -> bool:

    question = question.lower().strip()

    pattern = (
        r"\b(it|its|they|them|their|these|those)\b"
    )

    if re.search(pattern, question):

        return True

    follow_up_phrases = (
        "tell me more",
        "explain more",
        "and ",
        "can you elaborate"
    )

    return question.startswith(follow_up_phrases)


# NODE 1 - PREPARE CONVERSATION TURN

def prepare_turn_node(state: RAGState) -> dict:

    question = state["question"].strip()

    if not question:
        raise ValueError("Question cannot be empty")

    last_topic = state.get("last_topic", "")

    query_type = classify_query(question)

    is_follow_up = (
        query_type == "document_question"
        and detect_follow_up(question)
    )

    resolved_question = question

    needs_clarification = False

    if is_follow_up:

        if last_topic:

            question_keywords = [
                word
                for word in tokenize(question)
                if word not in FOLLOW_UP_WORDS
            ]

            combined_keywords = list(
                dict.fromkeys(
                    tokenize(last_topic)
                    + question_keywords
                )
            )

            resolved_question = " ".join(
                combined_keywords
            )

        else:

            needs_clarification = True

    print(f"\n[Memory] Previous topic: {last_topic or 'None'}")

    print(f"[Memory] Follow-up question: {is_follow_up}")

    print(f"[Memory] Resolved query: {resolved_question}")

    return {

        "messages": [
            HumanMessage(content=question)
        ],

        "resolved_question": resolved_question,

        "is_follow_up": is_follow_up,

        "needs_clarification": needs_clarification
    }


# FINAL NODE - REMEMBER CONVERSATION TURN

def remember_turn_node(state: RAGState) -> dict:

    answer = state["answer"]

    query_type = state.get("query_type")

    last_topic = state.get("last_topic", "")

    is_follow_up = state.get(
        "is_follow_up",
        False
    )

    verified = state.get(
        "evidence_verified",
        False
    )

    # Remember a new topic only when its evidence
    # has been successfully verified.

    if query_type == "document_question":

        if verified and not is_follow_up:

            last_topic = " ".join(
                tokenize(state["search_query"])
            )

        elif not verified and not is_follow_up:

            last_topic = ""

    elif query_type == "overview":

        last_topic = ""

    print(f"[Memory] Stored topic: {last_topic or 'None'}")

    return {

        "messages": [
            AIMessage(content=answer)
        ],

        "last_topic": last_topic
    }
