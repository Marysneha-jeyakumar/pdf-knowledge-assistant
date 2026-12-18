
from typing import TypedDict

from langchain_core.runnables import RunnableLambda

from app.core.config import LLM_PROVIDER


class Evidence(TypedDict):

    file_name: str

    page: int | None

    text: str


class DraftResponse(TypedDict):

    answer: str

    evidence: list[Evidence]


def render_evidence(evidence: list[Evidence]) -> str:

    sections = [
        "[MOCK MODE - Retrieved evidence only]"
    ]

    for item in evidence:

        sections.append(
            f"{item['text']}\n"
            f"[Source: {item['file_name']}, "
            f"Page {item['page']}]"
        )

    return "\n\n".join(sections)


def mock_draft(inputs: dict) -> DraftResponse:

    documents = inputs["documents"]

    evidence = []

    for document in documents[:2]:

        excerpt = document.page_content[:500].strip()

        if not excerpt:
            continue

        evidence.append({
            "file_name": document.metadata.get(
                "file_name",
                "Unknown"
            ),

            "page": document.metadata.get("page"),

            "text": excerpt
        })

    return {
        "answer": render_evidence(evidence),
        "evidence": evidence
    }


def build_draft_chain():

    if LLM_PROVIDER != "mock":
        raise ValueError(
            "Stage 4 currently supports MOCK mode only."
        )

    return RunnableLambda(mock_draft)


def verify_evidence(
    answer: str,
    evidence: list[Evidence],
    documents: list
) -> bool:

    if not evidence:
        return False

    for item in evidence:

        if not item["text"].strip():
            return False

        found = any(

            item["file_name"] == document.metadata.get(
                "file_name",
                "Unknown"
            )

            and item["page"] == document.metadata.get("page")

            and item["text"] in document.page_content

            for document in documents
        )

        if not found:
            return False

    return answer == render_evidence(evidence)
