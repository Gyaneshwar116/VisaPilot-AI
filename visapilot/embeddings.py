"""Initialize dense (Gemini) and sparse (FastEmbed BM25) embedding models."""

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import FastEmbedSparse

from visapilot.config import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL_NAME,
    GEMINI_API_KEY,
    SPARSE_MODEL_NAME,
)

REQUEST_TIMEOUT = 30
SPARSE_BATCH_SIZE = 64


def get_dense_embeddings(task_type: str | None = None) -> GoogleGenerativeAIEmbeddings:
    """
    Return the Gemini dense embedding model configured for Qdrant.
    """
    if not GEMINI_API_KEY or not GEMINI_API_KEY.strip():
        raise ValueError("GEMINI_API_KEY is missing in .env / visapilot/config.py")
    if not EMBEDDING_MODEL_NAME or not EMBEDDING_MODEL_NAME.strip():
        raise ValueError("EMBEDDING_MODEL_NAME is missing in visapilot/config.py")
    if EMBEDDING_DIMENSIONS <= 0:
        raise ValueError(f"EMBEDDING_DIMENSIONS must be positive, got {EMBEDDING_DIMENSIONS}")

    kwargs: dict = {
        "model": EMBEDDING_MODEL_NAME.strip(),
        "google_api_key": GEMINI_API_KEY.strip(),
        "output_dimensionality": EMBEDDING_DIMENSIONS,
        "request_options": {"timeout": REQUEST_TIMEOUT},
    }
    if task_type:
        kwargs["task_type"] = task_type

    return GoogleGenerativeAIEmbeddings(**kwargs)


def get_sparse_embeddings(batch_size: int = SPARSE_BATCH_SIZE) -> FastEmbedSparse:
    """
    Return the local FastEmbed BM25 sparse embedding model.
    """
    if not SPARSE_MODEL_NAME or not SPARSE_MODEL_NAME.strip():
        raise ValueError("SPARSE_MODEL_NAME is missing in visapilot/config.py")

    return FastEmbedSparse(
        model_name=SPARSE_MODEL_NAME.strip(),
        batch_size=batch_size,
    )


def get_embedding_models() -> tuple[GoogleGenerativeAIEmbeddings, FastEmbedSparse]:
    """
       Convenience helper returning (dense_model, sparse_model) together.
    """
    return get_dense_embeddings(), get_sparse_embeddings()


if __name__ == "__main__":
    sample_query = "What are the financial requirements for a UK Student visa?"
    sample_docs = [
        "UK Student visa applicants must show funds for tuition and living costs.",
        "US B-2 visitor visas cover tourism, vacation, and visiting family."]

    print(f"Testing dense embeddings ({EMBEDDING_MODEL_NAME}, dim={EMBEDDING_DIMENSIONS})...")

    dense_model = get_dense_embeddings()

    dense_query = dense_model.embed_query(sample_query)
    if len(dense_query) != EMBEDDING_DIMENSIONS:
        raise RuntimeError(f"Expected {EMBEDDING_DIMENSIONS} dims, got {len(dense_query)}")

    dense_docs = dense_model.embed_documents(sample_docs)
    if len(dense_docs) != len(sample_docs):
        raise RuntimeError(f"Batch mismatch: sent {len(sample_docs)} docs, got {len(dense_docs)} "
            "(upgrade langchain-google-genai to >= 4.2.4).")

    print(f"  OK | Query dim : {len(dense_query)}")
    print(f"  OK | Batch docs: {len(dense_docs)} vectors x {len(dense_docs[0])} dims")
    print(f"  Sample values  : {[round(v, 5) for v in dense_query[:5]]}")

    print(f"\nTesting sparse embeddings ({SPARSE_MODEL_NAME})...")
    sparse_model = get_sparse_embeddings()

    sparse_query = sparse_model.embed_query(sample_query)
    sparse_docs = sparse_model.embed_documents(sample_docs)

    print(f"  OK | Query non-zero tokens: {len(sparse_query.indices)}")
    print(f"  OK | Batch docs           : {len(sparse_docs)} sparse vectors")
    print(f"  Sample indices            : {sparse_query.indices[:5]}")
    print(f"  Sample values             : {[round(v, 4) for v in sparse_query.values[:5]]}")