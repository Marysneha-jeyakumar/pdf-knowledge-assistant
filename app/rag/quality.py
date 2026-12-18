
import re


STOP_WORDS = set("""
a an and are as at be by can do does for from how
i in is it me of on or that the this to was were
what when where which who why with you your please
tell explain about give uploaded document documents
pdf file files
""".split())


GREETINGS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening"
}


CORRECTIONS = {
    "quantam": "quantum",
    "langauge": "language",
    "recognisation": "recognition"
}


def tokenize(text: str) -> list[str]:

    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    result = []

    for word in words:

        if word in STOP_WORDS or len(word) < 2:
            continue

        # Simple plural normalization
        if word.endswith("s") and not word.endswith("ss") \
                and len(word) > 4:

            word = word[:-1]

        result.append(word)

    return result


def classify_query(question: str) -> str:

    question = question.lower().strip()

    cleaned = re.sub(r"[^\w\s]", "", question)

    if cleaned in GREETINGS:
        return "greeting"

    overview_phrases = [
        "main topic",
        "summarize the document",
        "document summary",
        "what is this pdf about"
    ]

    if any(phrase in question for phrase in overview_phrases):
        return "overview"

    return "document_question"


def rewrite_query(question: str) -> str:

    words = tokenize(question)

    corrected = [
        CORRECTIONS.get(word, word)
        for word in words
    ]

    unique_words = list(dict.fromkeys(corrected))

    return " ".join(unique_words) or question.strip()


def relevance_score(query: str, content: str) -> float:

    query_words = set(tokenize(query))

    document_words = set(tokenize(content))

    if not query_words:
        return 0.0

    matching = query_words & document_words

    return len(matching) / len(query_words)
