"""Document chunking, embedding, and FAISS vector retrieval pipeline."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.components.base import ComponentCapabilities, ComponentResult, ComputationalComponent

logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks while preferring sentence/word boundaries."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_overlap = min(chunk_overlap, max(0, chunk_size // 3))
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start + chunk_size // 2, end)
            if space_idx > start:
                end = space_idx
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - step_overlap)
    return chunks


class RAGPipelineComponent(ComputationalComponent):
    """Vector retrieval pipeline backed by Sentence Transformers (or TF-IDF fallback) + FAISS."""

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        top_k: int = 4,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        prefer_sentence_transformers: bool = True,
    ) -> None:
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.prefer_sentence_transformers = prefer_sentence_transformers
        self._st_model: Any | None = None
        self._st_load_failed = False

    def capabilities(self) -> ComponentCapabilities:
        return ComponentCapabilities(
            name="rag_pipeline",
            component_type="retrieval",
            description="Document chunking and FAISS semantic vector retrieval pipeline.",
            supports_tokens=False,
            model_name=self.embedding_model,
            provider="local_faiss",
        )

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def _get_sentence_transformer(self) -> Any | None:
        if not self.prefer_sentence_transformers or self._st_load_failed:
            return None
        if self._st_model is not None:
            return self._st_model
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.embedding_model, local_files_only=False)
            return self._st_model
        except Exception as exc:
            logger.warning(
                "Could not load SentenceTransformer '%s' (%s); falling back to TF-IDF + FAISS.",
                self.embedding_model,
                exc,
            )
            self._st_load_failed = True
            return None

    def _embed_with_st(self, model: Any, texts: list[str]) -> np.ndarray:
        vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")

    def _retrieve_chunks(
        self,
        query: str,
        chunk_records: list[dict[str, str]],
        top_k: int,
    ) -> tuple[list[dict[str, Any]], str]:
        texts = [c["text"] for c in chunk_records]
        st_model = self._get_sentence_transformer()

        if st_model is not None:
            doc_vecs = self._embed_with_st(st_model, texts)
            query_vec = self._embed_with_st(st_model, [query])
            backend_name = "sentence_transformers+faiss"
        else:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            matrix = vectorizer.fit_transform(texts + [query]).toarray().astype("float32")
            doc_vecs = matrix[:-1]
            query_vec = matrix[-1:]
            faiss.normalize_L2(doc_vecs)
            faiss.normalize_L2(query_vec)
            backend_name = "tfidf+faiss"

        dim = doc_vecs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(doc_vecs)

        k = min(top_k, len(chunk_records))
        scores, indices = index.search(query_vec, k)

        hits: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(chunk_records):
                continue
            rec = chunk_records[idx]
            hits.append(
                {
                    "source": rec["source"],
                    "chunk_index": rec["chunk_index"],
                    "text": rec["text"],
                    "score": float(max(0.0, score)),
                }
            )
        return hits, backend_name

    def execute(self, context: dict[str, Any]) -> ComponentResult:
        t0 = time.perf_counter()
        query = str(context.get("query", "")).strip()
        attachments = context.get("attachments") or []

        if not attachments:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return ComponentResult(
                component_name="rag_pipeline",
                status="failed",
                output_text="",
                latency_ms=elapsed,
                provider="local_faiss",
                model_name=self.embedding_model,
                cost_status="not_applicable",
                error_message="No document attachments were provided for retrieval.",
                error_code="missing_documents",
            )

        chunk_records: list[dict[str, str]] = []
        for att in attachments:
            if isinstance(att, dict):
                source = str(att.get("filename") or att.get("name") or "document.txt")
                content = str(att.get("content_text") or att.get("content") or "")
            else:
                source = getattr(att, "filename", "document.txt")
                content = getattr(att, "content_text", "")
            for idx, piece in enumerate(
                chunk_text(content, self.chunk_size, self.chunk_overlap)
            ):
                chunk_records.append(
                    {"source": source, "chunk_index": str(idx), "text": piece}
                )

        if not chunk_records:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return ComponentResult(
                component_name="rag_pipeline",
                status="failed",
                output_text="",
                latency_ms=elapsed,
                provider="local_faiss",
                model_name=self.embedding_model,
                cost_status="not_applicable",
                error_message="Attached documents contained no extractable text chunks.",
                error_code="empty_documents",
            )

        try:
            top_k = int(context.get("top_k", self.top_k))
            hits, backend_name = self._retrieve_chunks(query, chunk_records, top_k)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            summary = f"Retrieved {len(hits)} chunk(s) across {len(chunk_records)} total chunks via {backend_name}."
            return ComponentResult(
                component_name="rag_pipeline",
                status="completed",
                output_text=summary,
                latency_ms=elapsed,
                provider="local_faiss",
                model_name=self.embedding_model if backend_name.startswith("sentence") else "tfidf_vectorizer",
                cost_status="not_applicable",
                metadata={
                    "retriever_backend": backend_name,
                    "total_chunks": len(chunk_records),
                    "retrieved_chunks": hits,
                    "top_score": hits[0]["score"] if hits else 0.0,
                },
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return ComponentResult(
                component_name="rag_pipeline",
                status="failed",
                output_text="",
                latency_ms=elapsed,
                provider="local_faiss",
                model_name=self.embedding_model,
                cost_status="not_applicable",
                error_message=f"Document retrieval failed: {exc}",
                error_code="retrieval_error",
            )
