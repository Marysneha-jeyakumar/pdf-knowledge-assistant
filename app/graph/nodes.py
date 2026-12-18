
from app.graph.state import RAGState

from app.rag.answer_generator import generate_answer


# ==========================================
# NODE 1 - DOCUMENT RETRIEVAL
# ==========================================

def make_retrieve_node(retriever):

    def retrieve_documents_node(
        state: RAGState
    ) -> dict:

        print("\n[LangGraph] Retrieving documents...")

        question = state["question"].strip()

        if not question:
            raise ValueError(
                "Question cannot be empty"
            )

        # Use our existing ChromaDB retriever
        documents = retriever.invoke(question)

        print(
            f"[LangGraph] Retrieved {len(documents)} chunks"
        )

        # Return state updates
        return {
            "documents": documents,
            "retrieved_count": len(documents)
        }

    return retrieve_documents_node


# ==========================================
# NODE 2 - ANSWER GENERATION
# ==========================================

def make_generate_answer_node(answer_chain):

    def generate_answer_node(
        state: RAGState
    ) -> dict:

        print("\n[LangGraph] Generating answer...")

        question = state["question"]

        documents = state.get("documents", [])

        # Reuse our existing answer generator
        answer = generate_answer(
            answer_chain,
            question,
            documents
        )

        # Collect source information
        sources = []

        seen = set()

        for document in documents:

            file_name = document.metadata.get(
                "file_name"
            )

            page = document.metadata.get("page")

            key = (file_name, page)

            if key not in seen:

                sources.append({
                    "file_name": file_name,
                    "page": page
                })

                seen.add(key)

        print("[LangGraph] Answer generated")

        # Return state updates
        return {
            "answer": answer,
            "sources": sources
        }

    return generate_answer_node
