"""Qdrant client, hybrid collection setup, payload indexes, and chunk uploads."""

import os
import re
import time
import uuid

from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

from visapilot.config import (
    DENSE_VECTOR_NAME,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DIMENSIONS,
    LOCAL_QDRANT_PATH,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME,
    QDRANT_URL,
    SPARSE_VECTOR_NAME,
)
from visapilot.embeddings import get_dense_embeddings, get_sparse_embeddings

QDRANT_TIMEOUT = 60

# LangChain stores Document.metadata under the "metadata" payload key in Qdrant
INDEXED_KEYWORD_FIELDS = (
    "metadata.country",
    "metadata.visa_category",
    "metadata.source_file",
)


def get_qdrant_client(use_local: bool = False) -> QdrantClient:
    """Connect to Qdrant Cloud, or fall back to local on-disk Qdrant."""
    if not use_local and QDRANT_URL and QDRANT_API_KEY:
        return QdrantClient(
            url=QDRANT_URL.strip(),
            api_key=QDRANT_API_KEY.strip(),
            timeout=QDRANT_TIMEOUT,
            check_compatibility=False,
        )

    os.makedirs(LOCAL_QDRANT_PATH, exist_ok=True)
    print(f"[INFO] Using local Qdrant storage at: {LOCAL_QDRANT_PATH}")
    return QdrantClient(path=LOCAL_QDRANT_PATH)


def ensure_collection(
    client: QdrantClient,
    collection_name: str = QDRANT_COLLECTION_NAME,
    recreate: bool = False,
) -> None:
    """Create the hybrid Qdrant collection and keyword payload indexes if missing."""
    exists = client.collection_exists(collection_name)

    if exists and recreate:
        print(f"[INFO] Deleting existing collection '{collection_name}'...")
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        print(f"[INFO] Creating hybrid collection '{collection_name}'...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=EMBEDDING_DIMENSIONS,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        print(f"  OK | Collection '{collection_name}' created.")
    else:
        print(f"[INFO] Collection '{collection_name}' already exists.")

    if QDRANT_URL and QDRANT_API_KEY:
        for field_name in INDEXED_KEYWORD_FIELDS:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )


def get_vector_store(
    client: QdrantClient | None = None,
    dense_embeddings=None,
    sparse_embeddings=None,
    collection_name: str = QDRANT_COLLECTION_NAME,
    ensure_ready: bool = True,
) -> QdrantVectorStore:
    """Return a LangChain QdrantVectorStore configured for HYBRID retrieval."""
    client = client or get_qdrant_client()
    if ensure_ready:
        ensure_collection(client, collection_name=collection_name)

    dense_embeddings = dense_embeddings or get_dense_embeddings()
    sparse_embeddings = sparse_embeddings or get_sparse_embeddings()

    return QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name=DENSE_VECTOR_NAME,
        sparse_vector_name=SPARSE_VECTOR_NAME,
    )


def build_metadata_filter(
    country: str | None = None,
    visa_category: str | None = None,
    source_file: str | None = None,
) -> models.Filter | None:
    """Build a Qdrant Filter from optional country, category, or filename values."""
    conditions: list[models.FieldCondition] = []

    filters = (
        ("metadata.country", country),
        ("metadata.visa_category", visa_category),
        ("metadata.source_file", source_file),
    )

    for key, value in filters:
        if not value:
            continue
        cleaned = value.strip()
        if not cleaned or cleaned.lower() == "all":
            continue

        match_val = cleaned if key == "metadata.source_file" else cleaned.lower()
        conditions.append(
            models.FieldCondition(
                key=key,
                match=models.MatchValue(value=match_val),
            )
        )

    if not conditions:
        return None
    return models.Filter(must=conditions)


def _make_chunk_id(chunk, fallback_idx: int) -> str:
    """Generate a deterministic UUID5 so re-ingestion upserts instead of duplicating."""
    meta = chunk.metadata or {}
    key = (
        f"{meta.get('source_file', meta.get('source', 'unknown'))}::"
        f"{meta.get('page_number', meta.get('page', 0))}::"
        f"{meta.get('start_index', 0)}::"
        f"{meta.get('chunk_index', fallback_idx)}"
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _parse_retry_seconds(err_msg: str, default: float = 65.0) -> float:
    """Extract Google's suggested retry delay from a 429 error message."""
    match = re.search(
        r"(?:retry in |retryDelay['\"]?:\s*['\"])(\d+(?:\.\d+)?)s",
        err_msg,
        re.IGNORECASE,
    )
    if match:
        return max(float(match.group(1)) + 3.0, 15.0)
    return default


def upload_chunks(
    chunks: list,
    vector_store: QdrantVectorStore | None = None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
    batch_delay: float = 22.0,
    max_retries: int = 5,
    skip_existing: bool = True,
) -> int:
    """Embed and upsert chunks with resume support and Gemini Free Tier pacing."""
    if not chunks:
        print("[WARNING] No chunks provided to upload.")
        return 0

    vector_store = vector_store or get_vector_store()
    client = vector_store.client
    collection_name = vector_store.collection_name

    total = len(chunks)
    uploaded_now = 0
    skipped = 0

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        ids = [_make_chunk_id(doc, start + i) for i, doc in enumerate(batch)]

        if skip_existing:
            existing = client.retrieve(
                collection_name=collection_name,
                ids=ids,
                with_payload=False,
                with_vectors=False,
            )
            existing_ids = {str(point.id) for point in existing}
            pending = [
                (doc, doc_id)
                for doc, doc_id in zip(batch, ids)
                if doc_id not in existing_ids
            ]
            skipped += len(batch) - len(pending)

            if not pending:
                print(
                    f"  Skipped {min(start + batch_size, total)}/{total} "
                    f"(already in Qdrant)...",
                    flush=True,
                )
                continue

            batch_docs = [doc for doc, _ in pending]
            batch_ids = [doc_id for _, doc_id in pending]
        else:
            batch_docs, batch_ids = batch, ids

        for attempt in range(1, max_retries + 1):
            try:
                vector_store.add_documents(documents=batch_docs, ids=batch_ids)
                uploaded_now += len(batch_docs)
                done = skipped + uploaded_now
                print(
                    f"  Progress: {done}/{total} chunks "
                    f"(+{uploaded_now} new, {skipped} skipped)...",
                    flush=True,
                )
                break
            except Exception as err:
                msg = str(err)
                is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg

                if is_rate_limit and ("PerDay" in msg or "per_day" in msg.lower()):
                    print(
                        f"\n[QUOTA] Daily Gemini free-tier limit reached at "
                        f"{skipped + uploaded_now}/{total} chunks.\n"
                        f"Progress is saved in Qdrant—re-run "
                        f"'python -m visapilot.ingest' after 1:30 PM IST to finish."
                    )
                    return uploaded_now

                if not is_rate_limit or attempt == max_retries:
                    raise

                wait_s = _parse_retry_seconds(msg)
                print(
                    f"  [RATE LIMIT] Waiting {wait_s:.1f}s before retry "
                    f"({attempt}/{max_retries})...",
                    flush=True,
                )
                time.sleep(wait_s)

        if start + batch_size < total and batch_delay > 0:
            time.sleep(batch_delay)

    print(
        f"Upload complete: {uploaded_now} new chunks added "
        f"({skipped} already existed) in '{collection_name}'."
    )
    return uploaded_now


if __name__ == "__main__":
    print("Testing Qdrant connection and hybrid collection setup...")
    qdrant_client = get_qdrant_client()
    ensure_collection(qdrant_client, collection_name=QDRANT_COLLECTION_NAME)

    info = qdrant_client.get_collection(QDRANT_COLLECTION_NAME)
    print(f"  OK | Collection : {QDRANT_COLLECTION_NAME}")
    print(f"  OK | Status     : {info.status}")
    print(f"  OK | Points     : {info.points_count}")
    print(f"  OK | Payload idx: {list((info.payload_schema or {}).keys())}")