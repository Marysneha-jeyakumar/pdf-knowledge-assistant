
from langchain_core.runnables import RunnableLambda

from langchain_core.documents import Document

from app.core.config import LLM_PROVIDER


# ==========================================
# MOCK RESPONSE
# ==========================================

def mock_answer(inputs: dict) -> str:

    question = inputs["question"]

    context = inputs["context"]

    if not context.strip():
        return (
            "No relevant document context was found."
        )

    preview = context[:1500]

    return f"""
    [MOCK MODE - NO LLM API REQUEST]

    Your RAG workflow successfully retrieved
    document information.

    User Question:
    {question}

    Retrieved PDF Context:

    {preview}

    Note:
    This is a retrieval demonstration.
    It is not an AI-generated answer.
    """


# ==========================================
# BUILD ANSWER CHAIN
# ==========================================

def build_answer_chain():

    if LLM_PROVIDER == "mock":

        print(
            "[INFO] MOCK LLM enabled. "
            "No external API requests will be made."
        )

        return RunnableLambda(mock_answer)

    raise ValueError(
        f"Unsupported LLM provider: {LLM_PROVIDER}"
    )


# ==========================================
# GENERATE ANSWER
# ==========================================

def generate_answer(
    answer_chain,
    question: str,
    documents: list[Document]
):

    if not documents:

        return (
            "I couldn't find relevant information "
            "in the uploaded PDF documents."
        )

    context_parts = []

    for document in documents:

        file_name = document.metadata.get(
            "file_name",
            "Unknown"
        )

        page = document.metadata.get(
            "page",
            "Unknown"
        )

        context_parts.append(
            f"""
            Source: {file_name}
            Page: {page}

            {document.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    answer = answer_chain.invoke({
        "question": question,
        "context": context
    })

    return answer
