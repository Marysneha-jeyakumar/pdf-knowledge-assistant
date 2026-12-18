
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from app.core.config import LLM_PROVIDER

from app.retrieval.vector_store import (
    create_vector_store
)

from app.retrieval.hybrid_retriever import (
    HybridRetriever
)

from app.rag.draft import build_draft_chain

from app.graph.rag_workflow import build_rag_graph


def create_conversation_config():

    return {
        "configurable": {
            "thread_id": str(uuid4())
        }
    }


def show_history(graph, config):

    snapshot = graph.get_state(config)

    messages = snapshot.values.get(
        "messages",
        []
    )

    if not messages:

        print("\nNo conversation history.")

        return

    print("\n========== HISTORY ==========")

    for message in messages:

        role = (
            "You"
            if message.type == "human"
            else "Assistant"
        )

        print(f"\n{role}: {message.content}")

    print("\n=============================")


def main():

    vector_store = create_vector_store()

    retriever = HybridRetriever(
        vector_store,
        k=8
    )

    draft_chain = build_draft_chain()

    # Initialize short-term memory

    checkpointer = InMemorySaver()

    graph = build_rag_graph(
        retriever,
        draft_chain,
        checkpointer=checkpointer
    )

    # Create a new conversation

    config = create_conversation_config()

    print("\n================================")
    print("PDF KNOWLEDGE ASSISTANT")
    print("WITH CONVERSATION MEMORY")
    print("================================")

    print(f"LLM Mode: {LLM_PROVIDER.upper()}")

    print(
        "Thread:",
        config["configurable"]["thread_id"]
    )

    print("\nCommands:")
    print("/history - Show conversation history")
    print("/new     - Start a new conversation")
    print("exit     - Close application")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:

            break

        if not question:

            continue

        if question.lower() == "/history":

            show_history(graph, config)

            continue

        if question.lower() == "/new":

            config = create_conversation_config()

            print("\nNew conversation started.")

            print(
                "Thread:",
                config["configurable"]["thread_id"]
            )

            continue

        try:

            result = graph.invoke(
                {
                    "question": question
                },
                config=config
            )

            print("\n========== ASSISTANT ==========")

            print(result["answer"])

            print("\n========== MEMORY ==========")

            print(
                "Follow-up:",
                result.get("is_follow_up", False)
            )

            print(
                "Resolved question:",
                result.get("resolved_question")
            )

            print(
                "Current topic:",
                result.get("last_topic") or "None"
            )

            print(
                "Total messages:",
                len(result.get("messages", []))
            )

            print("\n========== RETRIEVAL ==========")

            print(
                "Search query:",
                result.get("search_query")
            )

            print(
                "Retrieved chunks:",
                result.get("retrieved_count", 0)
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
