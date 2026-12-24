"""Two-stage retrieval: Qdrant Hybrid Search (Dense + BM25 + RRF) -> Cross-Encoder Reranking."""

from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore

from visapilot.vector_store import build_metadata_filter, get_vector_store

RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def get_reranker(model_name: str = RERANKER_MODEL) -> TextCrossEncoder:
    """Load the local ONNX Cross-Encoder reranker (cache this in app.py)."""
    return TextCrossEncoder(model_name=model_name)


def retrieve_context(
    query: str,
    country: str | None = None,
    visa_category: str | None = None,
    fetch_k: int = 20,
    top_k: int = 5,
    vector_store: QdrantVectorStore | None = None,
    reranker: TextCrossEncoder | None = None,
) -> list[Document]:
    """Stage 1: Qdrant Hybrid + RRF (top 20) -> Stage 2: Cross-Encoder rerank (top 5)."""
    if not query or not query.strip():
        return []

    vector_store = vector_store or get_vector_store(ensure_ready=False)
    qdrant_filter = build_metadata_filter(country=country, visa_category=visa_category)

    # Stage 1: Hybrid search (Dense + BM25 fused with native RRF in Qdrant)
    candidates = vector_store.similarity_search_with_score(
        query=query.strip(),
        k=fetch_k,
        filter=qdrant_filter,
    )
    if not candidates:
        return []

    # Stage 2: Cross-Encoder reranking on the top candidates
    reranker = reranker or get_reranker()
    scores = list(reranker.rerank(query.strip(), [doc.page_content for doc, _ in candidates]))

    ranked = sorted(
        zip(scores, candidates),
        key=lambda item: float(item[0]),
        reverse=True,
    )

    results: list[Document] = []
    for rerank_score, (doc, rrf_score) in ranked[:top_k]:
        meta = dict(doc.metadata or {})
        meta["rrf_score"] = round(float(rrf_score), 4)
        meta["rerank_score"] = round(float(rerank_score), 4)
        results.append(Document(page_content=doc.page_content, metadata=meta))
    return results


def format_context_for_llm(docs: list[Document]) -> str:
    """Format retrieved chunks into numbered citation blocks for the LLM prompt."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata or {}
        header = (
            f"[Source {i}] {m.get('source_file', 'Unknown')} | "
            f"Page {m.get('page_number', '?')} | "
            f"{str(m.get('country', '')).upper()} - {str(m.get('visa_category', '')).title()}"
        )
        blocks.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(blocks)


if __name__ == "__main__":
    docs = retrieve_context(
        query="What financial documents are required for a UK Student visa?",
        country="uk",
        visa_category="student",
    )
    for i, d in enumerate(docs, 1):
        m = d.metadata
        print(f"#{i} | score={m['rerank_score']:+.3f} | {m['source_file']} p.{m['page_number']}")