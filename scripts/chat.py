
from app.core.config import LLM_PROVIDER

from app.retrieval.vector_store import create_vector_store

from app.retrieval.hybrid_retriever import HybridRetriever

from app.rag.draft import build_draft_chain

from app.graph.rag_workflow import build_rag_graph


def main():

    vector_store = create_vector_store()

    retriever = HybridRetriever(
        vector_store,
        k=8
    )

    draft_chain = build_draft_chain()

    graph = build_rag_graph(
        retriever,
        draft_chain
    )

    print("\n================================")
    print("INTELLIGENT PDF KNOWLEDGE ASSISTANT")
    print("================================")

    print(f"LLM Mode: {LLM_PROVIDER.upper()}")

    print("\nGraph Architecture:")

    print(graph.get_graph().draw_mermaid())

    print("\nType 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            continue

        try:

            result = graph.invoke({
                "question": question
            })

            print("\n========== ASSISTANT ==========")

            print(result["answer"])

            print("\n========== EXECUTION ==========")

            print(
                "Query type:",
                result.get("query_type")
            )

            print(
                "Search query:",
                result.get("search_query")
            )

            print(
                "Retrieved chunks:",
                result.get("retrieved_count", 0)
            )

            print(
                "Relevant chunks:",
                len(result.get("relevant_documents", []))
            )

            print(
                "Relevance score:",
                result.get("relevance_score", 0)
            )

            print(
                "Retries:",
                result.get("retry_count", 0)
            )

            print(
                "Evidence verified:",
                result.get("evidence_verified", False)
            )

            print("\n========== SOURCES ==========")

            for source in result.get("sources", []):

                print(
                    f"- {source['file_name']} "
                    f"(Page {source['page']})"
                )

            print("\n==============================")

        except Exception:

            import traceback

            traceback.print_exc()


if __name__ == "__main__":
    main()
