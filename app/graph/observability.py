
from time import perf_counter

from langgraph.config import get_stream_writer


def instrument_node(node_name, node_function):

    def wrapped_node(state):

        writer = get_stream_writer()

        start_time = perf_counter()

        # Notify that the node has started
        writer({
            "event": "node_started",
            "node": node_name
        })

        try:

            # Execute the original node
            result = node_function(state)

        except Exception as error:

            duration_ms = (
                perf_counter() - start_time
            ) * 1000

            writer({
                "event": "node_failed",
                "node": node_name,
                "duration_ms": round(duration_ms, 2),
                "error_type": type(error).__name__
            })

            # Allow LangGraph to handle the failure
            raise

        duration_ms = (
            perf_counter() - start_time
        ) * 1000

        # Notify that the node has finished
        writer({
            "event": "node_finished",
            "node": node_name,
            "duration_ms": round(duration_ms, 2)
        })

        return result

    return wrapped_node
