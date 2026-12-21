
from typing import Literal

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langgraph.types import (
    Command,
    interrupt
)

from app.graph.state import RAGState


CLARIFICATION_PROMPT = (
    "Which topic or dataset are you referring to? "
    "Please provide a complete question."
)


def clarify_question_node(
    state: RAGState
) -> Command[
    Literal["classify_query", "remember_turn"]
]:

    # Pause and wait for the user

    response = interrupt({
        "type": "clarification",
        "prompt": CLARIFICATION_PROMPT
    })

    # This code executes after resumption

    if (
        not isinstance(response, str)
        or not response.strip()
        or response.strip().lower() == "/cancel"
    ):

        return Command(
            update={
                "answer": (
                    "Clarification cancelled. "
                    "You can ask another question."
                ),
                "messages": [
                    AIMessage(
                        content=CLARIFICATION_PROMPT
                    ),
                    HumanMessage(content="Cancelled")
                ],
                "sources": [],
                "evidence_verified": False
            },
            goto="remember_turn"
        )

    clarified_question = response.strip()

    return Command(
        update={
            "question": clarified_question,
            "resolved_question": clarified_question,
            "needs_clarification": False,
            "is_follow_up": False,
            "retry_count": 0,
            "messages": [
                AIMessage(
                    content=CLARIFICATION_PROMPT
                ),
                HumanMessage(
                    content=clarified_question
                )
            ]
        },
        goto="classify_query"
    )
