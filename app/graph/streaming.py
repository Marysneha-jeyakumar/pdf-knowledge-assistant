
from time import perf_counter


def stream_graph(graph, graph_input, config=None):

    started = perf_counter()

    final_state = None

    node_timings = []

    for part in graph.stream(
        graph_input,
        config=config,
        stream_mode=[
            "updates",
            "values",
            "custom"
        ],
        version="v2"
    ):

        event_type = part["type"]

        data = part["data"]

        # Custom progress and timing events
        if event_type == "custom":

            if data.get("event") == "node_finished":

                node_timings.append({
                    "node": data["node"],
                    "duration_ms": data["duration_ms"]
                })

            yield data

        # Individual node state updates
        elif event_type == "updates":

            for node_name, update in data.items():

                if not isinstance(update, dict):
                    continue

                summary = {}

                for key in [
                    "query_type",
                    "retrieved_count",
                    "relevance_score",
                    "is_relevant",
                    "retry_count",
                    "evidence_verified"
                ]:

                    if key in update:

                        summary[key] = update[key]

                yield {
                    "event": "state_update",
                    "node": node_name,
                    "summary": summary
                }

        # Accumulated state
        elif event_type == "values":

            final_state = data

    if final_state is None:

        raise RuntimeError(
            "Graph did not return a final state."
        )

    duration_ms = (
        perf_counter() - started
    ) * 1000

    metrics = {
        "total_duration_ms": round(duration_ms, 2),
        "completed_nodes": len(node_timings),
        "node_timings": node_timings
    }

    yield {
        "event": "final",
        "state": final_state,
        "metrics": metrics
    }


def run_live(graph, graph_input, config=None):

    final_event = None

    for event in stream_graph(
        graph,
        graph_input,
        config
    ):

        event_type = event["event"]

        if event_type == "node_started":

            print(
                f"[START] {event['node']}",
                flush=True
            )

        elif event_type == "node_finished":

            print(
                f"[DONE] {event['node']} "
                f"({event['duration_ms']} ms)",
                flush=True
            )

        elif event_type == "node_failed":

            print(
                f"[FAILED] {event['node']} "
                f"- {event['error_type']}",
                flush=True
            )

        elif event_type == "state_update":

            if event["summary"]:

                print(
                    f"[STATE] {event['summary']}",
                    flush=True
                )

        elif event_type == "final":

            final_event = event

    if final_event is None:

        raise RuntimeError(
            "Graph streaming did not complete."
        )

    return (
        final_event["state"],
        final_event["metrics"]
    )
