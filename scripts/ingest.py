from app.core.config import PDF_DIR

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.text_splitter import split_documents

from app.retrieval.vector_store import create_vector_store


def main():

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(PDF_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    documents = []

    for pdf_file in pdf_files:

        print(f"Loading: {pdf_file.name}")

        loaded_docs = load_pdf(pdf_file)

        documents.extend(loaded_docs)

    print(f"Total pages loaded: {len(documents)}")

    chunks = split_documents(documents)

    print(f"Total chunks generated: {len(chunks)}")

    vector_store = create_vector_store(chunks)

    print("PDF documents successfully indexed!")

    print(f"Stored in: {vector_store}")


if __name__ == "__main__":
    main()