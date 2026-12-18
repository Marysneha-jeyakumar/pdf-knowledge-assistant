from app.graph.workflow import build_demo_graph


def main():

    # Build the graph
    graph = build_demo_graph()

    # Get user input
    question = input("\nEnter your question: ")

    # Execute the graph
    result = graph.invoke({
        "question": question
    })

    # Display final result
    print("\n========== GRAPH RESULT ==========")

    print("Question:", result["question"])

    print(
        "Normalized:",
        result["normalized_question"]
    )

    print("Question Length:", 
          result["question_length"])

    print("Word Count:", 
          result["word_count"])

    print(
        "Response:",
        result["response"]
    )

    print("==================================")

    # Display graph structure
    print("\nGraph Architecture:")
    print(graph.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()