from app.rag.answer_generator import generate_answer


def run_rag(
    question: str,
    retriever,
    answer_chain
):

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    # Step 1: Retrieve relevant documents
    documents = retriever.invoke(question)

    # Step 2: Generate answer
    answer = generate_answer(
        answer_chain,
        question,
        documents
    )

    # Step 3: Collect source information
    sources = []

    seen = set()

    for document in documents:

        source = {
            "file_name": document.metadata.get("file_name"),
            "page": document.metadata.get("page")
        }

        key = (
            source["file_name"],
            source["page"]
        )

        if key not in seen:
            sources.append(source)
            seen.add(key)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_count": len(documents)
    }