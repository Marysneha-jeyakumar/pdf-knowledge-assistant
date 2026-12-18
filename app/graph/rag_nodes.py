
from app.graph.state import RAGState

from app.rag.quality import (
    classify_query,
    rewrite_query,
    relevance_score
)

from app.rag.draft import verify_evidence


MAX_RETRIES = 1

RELEVANCE_THRESHOLD = 0.50

TOP_DOCUMENTS = 4


# NODE 1 - QUERY CLASSIFICATION


def classify_query_node(state: RAGState) -> dict:

    question = state["question"].strip()

    if not question:
        raise ValueError("Question cannot be empty")

    query_type = classify_query(question)

    search_query = state.get(
        "resolved_question",
        question
    )

    if state.get("needs_clarification", False):

        query_type = "clarification"

    elif query_type == "overview":

        search_query = (
            "abstract introduction conclusion summary"
        )

    print(f"\n[Classifier] Query type: {query_type}")

    return {
        "query_type": query_type,
        "search_query": search_query,
        "retry_count": 0,
        "documents": [],
        "ranked_documents": [],
        "relevant_documents": [],
        "retrieved_count": 0,
        "relevance_score": 0.0,
        "is_relevant": False,
        "answer": "",
        "evidence": [],
        "evidence_verified": False,
        "sources": []
    }

def route_after_classification(state: RAGState) -> str:

    if state["query_type"] in [
        "greeting",
        "clarification"
    ]:

        return "direct_response"

    return "retrieve_documents"


# NODE 2 - DIRECT RESPONSE

def direct_response_node(state: RAGState) -> dict:

    print("[Graph] Direct response")

    if state["query_type"] == "clarification":

        answer = (
            "Could you specify which topic, dataset "
            "or document you are referring to?"
        )

    else:

        answer = (
            "Hello! I am your PDF Knowledge Base Assistant. "
            "Ask me a question about your indexed documents."
        )

    return {
        "answer": answer,
        "sources": []
    }


# NODE 3 - HYBRID RETRIEVAL

def make_retrieve_node(retriever):

    def retrieve_documents_node(state: RAGState) -> dict:

        query = state["search_query"]

        print(f"\n[Retrieval] Searching: {query}")

        documents = retriever.invoke(query)

        return {
            "documents": documents,
            "retrieved_count": len(documents)
        }

    return retrieve_documents_node


# NODE 4 - RERANK DOCUMENTS

def rerank_documents_node(state: RAGState) -> dict:

    query = state["search_query"]

    documents = state.get("documents", [])

    ranked_documents = sorted(
        documents,
        key=lambda document: relevance_score(
            query,
            document.page_content
        ),
        reverse=True
    )

    ranked_documents = ranked_documents[:TOP_DOCUMENTS]

    print(f"\n[Rerank] Selected {len(ranked_documents)} chunks")

    return {
        "ranked_documents": ranked_documents
    }


# NODE 5 - DOCUMENT GRADING

def grade_documents_node(state: RAGState) -> dict:

    query = state["search_query"]

    documents = state.get("ranked_documents", [])

    threshold = RELEVANCE_THRESHOLD

    if state["query_type"] == "overview":
        threshold = 0.25

    relevant_documents = []

    scores = []

    for document in documents:

        score = relevance_score(
            query,
            document.page_content
        )

        scores.append(score)

        print(
            f"[Grader] Page "
            f"{document.metadata.get('page')}: "
            f"{score:.2f}"
        )

        if score >= threshold:

            relevant_documents.append(document)

    is_relevant = bool(relevant_documents)

    print(f"[Grader] Relevant: {is_relevant}")

    return {
        "relevant_documents": relevant_documents,
        "relevance_score": max(scores, default=0.0),
        "is_relevant": is_relevant
    }


def route_after_grading(state: RAGState) -> str:

    if state["is_relevant"]:

        return "generate_answer"

    if state.get("retry_count", 0) < MAX_RETRIES:

        return "rewrite_query"

    return "fallback_answer"


# NODE 6 - QUERY REWRITING

def rewrite_query_node(state: RAGState) -> dict:

    query = rewrite_query(state["search_query"])

    retry_count = state.get("retry_count", 0) + 1

    print(f"\n[Rewrite] Query: {query}")

    print(f"[Rewrite] Attempt: {retry_count}/{MAX_RETRIES}")

    return {
        "search_query": query,
        "retry_count": retry_count
    }


# NODE 7 - GENERATE STRUCTURED ANSWER

def make_generate_answer_node(draft_chain):

    def generate_answer_node(state: RAGState) -> dict:

        print("\n[Generator] Creating structured draft")

        draft = draft_chain.invoke({
            "question": state["question"],
            "documents": state["relevant_documents"]
        })

        return {
            "answer": draft["answer"],
            "evidence": draft["evidence"]
        }

    return generate_answer_node


# NODE 8 - VERIFY SUPPORTING EVIDENCE

def verify_answer_node(state: RAGState) -> dict:

    verified = verify_evidence(
        state["answer"],
        state.get("evidence", []),
        state.get("relevant_documents", [])
    )

    print(f"\n[Verifier] Evidence verified: {verified}")

    sources = []

    seen = set()

    if verified:

        for item in state["evidence"]:

            key = (item["file_name"], item["page"])

            if key not in seen:

                sources.append({
                    "file_name": item["file_name"],
                    "page": item["page"]
                })

                seen.add(key)

    return {
        "evidence_verified": verified,
        "sources": sources
    }


def route_after_verification(state: RAGState) -> str:

    if state["evidence_verified"]:

        return "complete"

    return "fallback_answer"


# NODE 9 - FALLBACK RESPONSE

def fallback_answer_node(state: RAGState) -> dict:

    print("\n[Graph] Returning fallback response")

    return {
        "answer": (
            "I could not find or verify sufficient "
            "supporting evidence in the indexed documents. "
            "Please try asking a more specific question."
        ),
        "evidence": [],
        "evidence_verified": False,
        "sources": []
    }
