
from langchain_core.documents import Document

from langchain_core.runnables import RunnableLambda

from langgraph.checkpoint.memory import InMemorySaver

from app.rag.draft import mock_draft

from app.graph.rag_workflow import build_rag_graph

from app.graph.streaming import run_live


class DemoRetriever:

    def invoke(self, question):

        return [
            Document(
                page_content=(
                    "DemoDataset contains 50 classes "
                    "for a fictional image recognition study."
                ),
                metadata={
                    "file_name": "synthetic_demo.pdf",
                    "page": 1
                }
            )
        ]


def main():

    graph = build_rag_graph(
        DemoRetriever(),
        RunnableLambda(mock_draft),
        checkpointer=InMemorySaver()
    )

    config = {
        "configurable": {
            "thread_id": "synthetic_demo"
        },
        "run_name": "Stage 7 Trace Demo",
        "tags": [
            "development",
            "synthetic",
            "mock"
        ]
    }

    result, metrics = run_live(
        graph,
        {
            "question": "What is DemoDataset?"
        },
        config
    )

    print("\nAnswer:", result["answer"])

    print("\nMetrics:", metrics)


if __name__ == "__main__":
    main()
