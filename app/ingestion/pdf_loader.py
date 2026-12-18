from pathlib import Path

import pymupdf

from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    documents = []

    with pymupdf.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            document = Document(
                page_content=text,
                metadata={
                    "source": str(pdf_path.resolve()),
                    "file_name": pdf_path.name,
                    "page": page_number
                }
            )

            documents.append(document)

    if not documents:
        raise ValueError(
            "No extractable text found. "
            "This PDF may require OCR."
        )

    return documents