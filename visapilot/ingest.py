"""One-time offline ingestion pipeline: PDFs -> Chunks -> Qdrant Cloud."""

import argparse
import json
import os
import time

from langchain_core.documents import Document

from visapilot.chunking import chunk_documents
from visapilot.config import QDRANT_COLLECTION_NAME, check_api_keys
from visapilot.doc_loader import load_all_documents
from visapilot.vector_store import (
    ensure_collection,
    get_qdrant_client,
    get_vector_store,
    upload_chunks,
)

CHUNKS_CACHE_PATH = os.path.join("database", "chunks_cache.json")


def _save_chunks_cache(chunks: list[Document]) -> None:
    """Save parsed chunks locally so RapidOCR doesn't re-run on resume."""
    os.makedirs(os.path.dirname(CHUNKS_CACHE_PATH), exist_ok=True)
    data = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in chunks
    ]
    with open(CHUNKS_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"  OK | Saved {len(chunks)} chunks to {CHUNKS_CACHE_PATH}")


def _load_chunks_cache() -> list[Document]:
    """Load previously parsed and chunked documents from disk."""
    with open(CHUNKS_CACHE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in data
    ]


def run_ingestion(recreate: bool = False, refresh_cache: bool = False) -> None:
    """Load official visa PDFs, chunk them, and index into Qdrant."""
    start_time = time.time()

    print("=" * 50)
    print("VISAPILOT INGESTION PIPELINE")
    print("=" * 50)

    print("\n[1/4] Checking API keys and config...")
    check_api_keys()
    print("  OK | All required keys found.")

    if not refresh_cache and os.path.exists(CHUNKS_CACHE_PATH):
        print(f"\n[2-3/4] Loading cached chunks from {CHUNKS_CACHE_PATH}...")
        chunks = _load_chunks_cache()
        print(f"  OK | Loaded {len(chunks)} chunks (skipped PDF/OCR).")
    else:
        print("\n[2/4] Loading PDF documents from data/...")
        documents = load_all_documents()
        if not documents:
            raise RuntimeError("No documents loaded. Check your data/ folders.")
        print(f"  OK | Loaded {len(documents)} page(s).")

        print("\n[3/4] Chunking documents...")
        chunks = chunk_documents(documents)
        if not chunks:
            raise RuntimeError("No chunks produced. Check chunking configuration.")
        _save_chunks_cache(chunks)

    print(
        f"\n[4/4] Uploading {len(chunks)} chunks to Qdrant ('{QDRANT_COLLECTION_NAME}')..."
    )
    client = get_qdrant_client()
    ensure_collection(
        client,
        collection_name=QDRANT_COLLECTION_NAME,
        recreate=recreate,
    )
    vector_store = get_vector_store(
        client=client,
        collection_name=QDRANT_COLLECTION_NAME,
        ensure_ready=False,
    )
    uploaded = upload_chunks(
        chunks,
        vector_store=vector_store,
        skip_existing=not recreate,
    )

    info = client.get_collection(QDRANT_COLLECTION_NAME)
    elapsed = time.time() - start_time

    print("\n" + "=" * 50)
    print("INGESTION COMPLETE")
    print("=" * 50)
    print(f"  Collection     : {QDRANT_COLLECTION_NAME}")
    print(f"  New chunks     : {uploaded}")
    print(f"  Total points   : {info.points_count}")
    print(f"  Status         : {info.status}")
    print(f"  Elapsed time   : {elapsed:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest VisaPilot PDFs into Qdrant.")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Qdrant collection before uploading.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Re-run PDF parsing and OCR instead of using database/chunks_cache.json.",
    )
    args = parser.parse_args()

    run_ingestion(recreate=args.recreate, refresh_cache=args.refresh_cache)