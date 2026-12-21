
from time import perf_counter


def stream_graph(graph, graph_input, config=None):

    started = perf_counter()

    final_state = None

    node_timings = []

    pending_interrupts = []

    for part in graph.stream(
        graph_input,
        config=config,
        stream_mode=[
            "updates",
            "values",
            "custom"
        ],
        subgraphs=True,
        version="v2"
    ):

        event_type = part["type"]

        data = part["data"]

        namespace = part["ns"]

        # Custom progress events

        if event_type == "custom":

            if not isinstance(data, dict):
                continue

            if data.get("event") == "node_finished":

                node_timings.append({
                    "node": data["node"],
                    "duration_ms": data["duration_ms"]
                })

            yield data

        # Individual state updates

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

        # Only retain the ROOT graph state

        elif event_type == "values" and not namespace:

            final_state = data

            pending_interrupts = list(
                part.get("interrupts", ())
            )

    if final_state is None:

        raise RuntimeError(
            "Graph did not return a final state."
        )

    paused = bool(pending_interrupts)

    metrics = {
        "total_duration_ms": round(
            (perf_counter() - started) * 1000,
            2
        ),

        "completed_nodes": len(node_timings),

        "node_timings": node_timings,

        "status": (
            "paused" if paused else "completed"
        )
    }

    yield {
        "event": "paused" if paused else "final",
        "state": final_state,
        "metrics": metrics,
        "interrupts": [
            item.value
            for item in pending_interrupts
        ]
    }


def run_live(graph, graph_input, config=None):

    final_event = None

    for event in stream_graph(
        graph,
        graph_input,
        config
    ):

        kind = event["event"]

        if kind == "node_started":

            print(
                f"[START] {event['node']}",
                flush=True
            )

        elif kind == "node_finished":

            print(
                f"[DONE] {event['node']} "
                f"({event['duration_ms']} ms)",
                flush=True
            )

        elif kind == "node_failed":

            print(
                f"[ATTEMPT FAILED] {event['node']} "
                f"- {event['error_type']}",
                flush=True
            )

        elif kind == "state_update":

            if event["summary"]:

                print(
                    f"[STATE] {event['summary']}",
                    flush=True
                )

        elif kind in ["final", "paused"]:

            final_event = event

            if kind == "paused":

                print("\n[WORKFLOW PAUSED]")

                for payload in event["interrupts"]:

                    if isinstance(payload, dict):

                        print(
                            payload.get("prompt", payload)
                        )

                    else:

                        print(payload)

    if final_event is None:

        raise RuntimeError(
            "Graph streaming did not finish."
        )

    return (
        final_event["state"],
        final_event["metrics"]
    )
