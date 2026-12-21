
from uuid import uuid4

from itertools import islice

from app.core.config import LLM_PROVIDER

from app.retrieval.vector_store import (
    create_vector_store
)

from langgraph.types import Command

from app.retrieval.hybrid_retriever import (
    HybridRetriever
)

from app.rag.draft import build_draft_chain

from app.graph.rag_workflow import build_rag_graph

from app.graph.checkpointing import open_checkpointer

from app.graph.streaming import run_live


def make_config(thread_id):

    return {
        "configurable": {
            "thread_id": thread_id
        },
        "run_name": "PDF Knowledge Assistant",
        "tags": [
            "stage-07",
            LLM_PROVIDER
        ],
        "metadata": {
            "llm_provider": LLM_PROVIDER,
            "stage": 7
        }
    }


def print_result(result, metrics):

    print("\n========== ASSISTANT ==========")

    print(result.get("answer", ""))

    print("\n========== SOURCES ==========")

    for source in result.get("sources", []):

        print(
            f"- {source['file_name']} "
            f"(Page {source['page']})"
        )

    print("\n========== MEMORY ==========")

    print("Last topic:", result.get("last_topic"))

    print(
        "Follow-up:",
        result.get("is_follow_up", False)
    )

    print(
        "Total messages:",
        len(result.get("messages", []))
    )

    print("\n========== PERFORMANCE ==========")

    print(
        "Total duration:",
        metrics["total_duration_ms"],
        "ms"
    )

    print(
        "Completed node executions:",
        metrics["completed_nodes"]
    )

    print(
        "Retries:",
        result.get("retry_count", 0)
    )

    print(
        "Evidence verified:",
        result.get("evidence_verified", False)
    )

    print("\nNode timings:")

    for item in metrics["node_timings"]:

        print(
            f"- {item['node']}: "
            f"{item['duration_ms']} ms"
        )

    if LLM_PROVIDER == "mock":

        print("\nLLM API tokens used: 0")


def show_history(graph, config):

    snapshot = graph.get_state(config)

    messages = snapshot.values.get("messages", [])

    if not messages:

        print("No conversation history.")
        return

    for message in messages:

        print(
            f"\n{message.type.upper()}: "
            f"{message.content}"
        )


def show_state(graph, config):

    snapshot = graph.get_state(config)

    state = snapshot.values

    print("Question:", state.get("question"))

    print("Search query:", state.get("search_query"))

    print("Topic:", state.get("last_topic"))

    print("Messages:", len(state.get("messages", [])))

    print("Pending nodes:", snapshot.next)


def show_checkpoints(graph, config):

    for snapshot in islice(
        graph.get_state_history(config),
        5
    ):

        print("\nCheckpoint:")

        print(snapshot.config["configurable"])

        print("Created:", snapshot.created_at)

        print("Next:", snapshot.next)


def chat_loop(graph):

    thread_id = input(
        "Conversation ID [conversation_001]: "
    ).strip() or "conversation_001"

    config = make_config(thread_id)

    print(
        "\nCommands: /new, /use ID, /history, "
        "/state, /checkpoints, /resume, /cancel, exit"
    )

    while True:

        pending = get_pending_interrupts(
            graph,
            config
        )

        if pending:

            print("\n[Waiting for clarification]")

            for item in pending:

                payload = item.value

                if isinstance(payload, dict):

                    print(
                        payload.get("prompt", payload)
                    )

                else:

                    print(payload)

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("Conversation saved.")
            break

        if not question:

            continue

        try:

            if question == "/history":

                show_history(graph, config)
                continue

            if question == "/state":

                show_state(graph, config)
                continue

            if question == "/checkpoints":

                show_checkpoints(graph, config)
                continue

            if question == "/new":

                config = make_config(str(uuid4()))

                print(
                    "New conversation:",
                    config["configurable"]["thread_id"]
                )

                continue

            if question.startswith("/use "):

                new_thread = question[5:].strip()

                if new_thread:

                    config = make_config(new_thread)

                    print(
                        "Active conversation:",
                        new_thread
                    )

                continue

            snapshot = graph.get_state(config)

            # Handle a human-in-the-loop pause

            if pending:

                if question.startswith("/") \
                        and question != "/cancel":

                    print(
                        "Enter a complete question "
                        "or use /cancel."
                    )

                    continue

                graph_input = Command(
                    resume=question
                )

            # Recover from an execution error

            elif question == "/resume":

                if not snapshot.next:

                    print("No unfinished workflow.")
                    continue

                graph_input = None

            # New conversation turn

            else:

                if question == "/cancel":

                    print("No pending clarification.")
                    continue

                if snapshot.next:

                    print(
                        "Unfinished execution found. "
                        "Use /resume."
                    )

                    continue

                graph_input = {
                    "question": question
                }

            result, metrics = run_live(
                graph,
                graph_input,
                config
            )

            if metrics["status"] == "paused":

                # Don't display an unfinished answer

                continue

            print_result(result, metrics)

        except Exception:

            import traceback
            traceback.print_exc()

def get_pending_interrupts(graph, config):

    snapshot = graph.get_state(config)

    return [
        item
        for task in snapshot.tasks
        for item in task.interrupts
    ]


def main():

    vector_store = create_vector_store()

    retriever = HybridRetriever(
        vector_store,
        k=8
    )

    draft_chain = build_draft_chain()

    print("\nPDF KNOWLEDGE BASE ASSISTANT")

    print("Stage 7 - Live Streaming")

    print("LLM Mode:", LLM_PROVIDER.upper())

    with open_checkpointer() as checkpointer:

        graph = build_rag_graph(
    retriever,
    draft_chain,
    checkpointer=checkpointer,
    parallel_retrieval=True,
    human_clarification=True
)
        chat_loop(graph)


if __name__ == "__main__":
    main()
