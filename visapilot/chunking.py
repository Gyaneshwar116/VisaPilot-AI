"""Split parsed visa pages into clean, overlapping chunks for Qdrant."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from visapilot.config import (
    ADD_START_INDEX,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    STRIP_WHITESPACE,
    TEXT_SEPARATORS,
)
from visapilot.constants import META_CHUNK_INDEX

MIN_CHUNK_CHARS = 30  # Skip tiny footer/page-number fragments


def create_text_splitter() -> RecursiveCharacterTextSplitter:
    """Build the Markdown-aware recursive character text splitter."""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=TEXT_SEPARATORS,
        add_start_index=ADD_START_INDEX,
        strip_whitespace=STRIP_WHITESPACE,
    )


def chunk_documents(documents: list) -> list:
    """Split page-level Documents into chunks and attach chunk_index metadata."""
    if not documents:
        print("[WARNING] No documents provided to chunk.")
        return []

    splitter = create_text_splitter()
    raw_chunks = splitter.split_documents(documents)

    clean_chunks = []
    for idx, chunk in enumerate(raw_chunks):
        text = chunk.page_content.strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue

        chunk.page_content = text
        chunk.metadata[META_CHUNK_INDEX] = idx
        clean_chunks.append(chunk)

    print(
        f"Chunking complete: {len(documents)} pages -> {len(clean_chunks)} chunks "
        f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )
    return clean_chunks


if __name__ == "__main__":
    # Fast standalone test on 1 text-based PDF (no OCR wait)
    from langchain_pymupdf4llm import PyMuPDF4LLMLoader

    sample_pdf = "data/uk/UK_Student_Caseworker_v15.pdf"
    print(f"Testing chunking on: {sample_pdf}")

    sample_pages = PyMuPDF4LLMLoader(sample_pdf, mode="page", use_ocr=False).load()[:5]
    chunks = chunk_documents(sample_pages)

    if chunks:
        print("\nSample chunk metadata:", chunks[0].metadata)
        print("Sample chunk length:", len(chunks[0].page_content))
        print("\nSample chunk text:\n", chunks[0].page_content[:400])