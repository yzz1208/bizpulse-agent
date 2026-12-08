"""Hybrid RAG engine combining BM25 lexical search, dense vector similarity, and RRF fusion.

Key design highlights for production Agentic RAG:
- Markdown-aware hierarchical chunking with heading breadcrumbs and overlap
- Bilingual tokenizer (English word tokens + CJK unigrams/bigrams) for BM25Okapi
- Pluggable Dense Embedding backend:
  * Optional OpenAI-compatible Embeddings API when configured
  * Deterministic local TF-IDF dense vector projection (zero external model downloads)
- Reciprocal Rank Fusion (RRF) + cross-signal reranking with transparent rank provenance
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class DocumentChunk:
    """Single indexed knowledge chunk with source & heading metadata."""

    chunk_id: str
    source: str
    section: str
    content: str


@dataclass(frozen=True)
class RetrievalHit:
    """Grounded retrieval hit with hybrid scoring telemetry."""

    chunk_id: str
    source: str
    section: str
    content: str
    final_score: float
    rrf_score: float
    bm25_rank: int | None
    vector_rank: int | None
    vector_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "section": self.section,
            "content": self.content,
            "final_score": round(self.final_score, 5),
            "rrf_score": round(self.rrf_score, 5),
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "vector_score": round(self.vector_score, 4),
        }


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text into ASCII words + CJK unigrams & bigrams."""
    text_lower = text.lower()
    tokens: list[str] = []
    tokens.extend(re.findall(r"[a-z0-9_]+", text_lower))
    for run in re.findall(r"[\u4e00-\u9fff]+", text_lower):
        # Unigrams capture atomic semantics; bigrams capture Chinese compound words
        tokens.extend(list(run))
        if len(run) >= 2:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def chunk_markdown_directory(
    knowledge_dir: Path,
    max_chunk_chars: int = 850,
    overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Load markdown files and split into heading-scoped, overlap-bounded chunks."""
    chunks: list[DocumentChunk] = []
    if not knowledge_dir.exists():
        return chunks

    for md_file in sorted(knowledge_dir.glob("*.md")):
        raw_text = md_file.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        doc_title = md_file.stem
        current_heading = doc_title
        buffer: list[str] = []
        sec_idx = 0

        def emit_section(
            heading: str,
            section_lines: list[str],
            source_name: str = md_file.name,
            source_stem: str = md_file.stem,
        ) -> None:
            nonlocal sec_idx
            body = "\n".join(section_lines).strip()
            if not body:
                return
            if len(body) <= max_chunk_chars:
                sec_idx += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source_stem}#{sec_idx:02d}",
                        source=source_name,
                        section=heading,
                        content=body,
                    )
                )
                return

            # Sliding window sub-chunking for long sections
            start = 0
            while start < len(body):
                end = min(len(body), start + max_chunk_chars)
                piece = body[start:end].strip()
                if piece:
                    sec_idx += 1
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{source_stem}#{sec_idx:02d}",
                            source=source_name,
                            section=heading,
                            content=piece,
                        )
                    )
                if end >= len(body):
                    break
                start = max(start + 1, end - overlap_chars)

        for line in lines:
            if line.startswith("# "):
                emit_section(current_heading, buffer)
                doc_title = line[2:].strip()
                current_heading = doc_title
                buffer = [line]
            elif line.startswith(("## ", "### ")):
                emit_section(current_heading, buffer)
                current_heading = f"{doc_title} > {line.lstrip('#').strip()}"
                buffer = [line]
            else:
                buffer.append(line)
        emit_section(current_heading, buffer)

    return chunks


class EmbeddingBackend(Protocol):
    """Protocol for pluggable dense vector embedding providers."""

    def fit_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class LocalHashedTFIDFEmbedding:
    """Fast, deterministic local dense vectorizer using TF-IDF weighted feature hashing.

    Produces L2-normalized dense float32 vectors without external model downloads,
    serving as a reliable offline dense retrieval backend.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self._idf: dict[str, float] = {}

    def _hash_feature(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % self.dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        return bucket, sign

    def _vectorize(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vec
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        for tok, count in tf.items():
            idf = self._idf.get(tok, 1.0)
            weight = (1.0 + math.log(count)) * idf
            # Boost multi-character terms & CJK bigrams over single characters
            if len(tok) >= 2:
                weight *= 1.6
            bucket, sign = self._hash_feature(tok)
            vec[bucket] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        tokenized = [tokenize_bilingual(t) for t in texts]
        n_docs = max(1, len(tokenized))
        df: dict[str, int] = {}
        for toks in tokenized:
            for tok in set(toks):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {
            tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for tok, freq in df.items()
        }
        if not tokenized:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vectorize(toks) for toks in tokenized])

    def embed_query(self, query: str) -> np.ndarray:
        return self._vectorize(tokenize_bilingual(query))


class OpenAIEmbeddingBackend:
    """OpenAI-compatible remote Embeddings API backend."""

    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 30.0) -> None:
        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        arr = np.asarray([item.embedding for item in resp.data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    def fit_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return self._embed_batch(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed_batch([query])[0]


class HybridKnowledgeRetriever:
    """Hybrid retriever fusing BM25Okapi + Dense Vector cosine similarity via RRF."""

    def __init__(
        self,
        knowledge_dir: Path,
        embedding_backend: EmbeddingBackend | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 0.55,
        vector_weight: float = 0.45,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self._backend: EmbeddingBackend = embedding_backend or LocalHashedTFIDFEmbedding()

        self.chunks: list[DocumentChunk] = chunk_markdown_directory(knowledge_dir)
        self._corpus_texts = [f"{c.source}\n{c.section}\n{c.content}" for c in self.chunks]
        self._tokenized_corpus = [tokenize_bilingual(t) for t in self._corpus_texts]

        self._bm25: BM25Okapi | None = (
            BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
        )
        self._doc_vectors: np.ndarray = (
            self._backend.fit_documents(self._corpus_texts)
            if self._corpus_texts
            else np.zeros((0, 1), dtype=np.float32)
        )

    def search(self, query: str, top_k: int = 4) -> list[RetrievalHit]:
        """Execute hybrid retrieval with RRF fusion and lightweight heading/phrase reranking."""
        if not self.chunks or self._bm25 is None:
            return []

        query_clean = query.strip()
        if not query_clean:
            return []

        q_tokens = tokenize_bilingual(query_clean)
        n = len(self.chunks)

        # 1. BM25 lexical ranking
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64)
        bm25_order = [idx for idx in np.argsort(-bm25_scores) if bm25_scores[idx] > 0.0]
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        # 2. Dense vector cosine similarity ranking
        q_vec = self._backend.embed_query(query_clean)
        vec_scores = self._doc_vectors @ q_vec
        vec_order = [idx for idx in np.argsort(-vec_scores) if vec_scores[idx] > 0.0]
        vec_rank_map = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

        # 3. Reciprocal Rank Fusion (RRF) + cross-signal rerank boost
        candidate_indices = set(bm25_rank_map.keys()) | set(vec_rank_map.keys())
        if not candidate_indices:
            candidate_indices = set(range(min(n, top_k)))

        query_lower = query_clean.lower()
        q_bigrams = {t for t in q_tokens if len(t) >= 2}

        hits: list[RetrievalHit] = []
        for idx in candidate_indices:
            b_rank = bm25_rank_map.get(idx)
            v_rank = vec_rank_map.get(idx)

            rrf = 0.0
            if b_rank is not None:
                rrf += self.bm25_weight / (self.rrf_k + b_rank)
            if v_rank is not None:
                rrf += self.vector_weight / (self.rrf_k + v_rank)

            chunk = self.chunks[idx]
            section_lower = chunk.section.lower()
            content_lower = chunk.content.lower()

            # Cross-signal reranking boost: title coverage + exact phrase match
            rerank_multiplier = 1.0
            if query_lower in content_lower or query_lower in section_lower:
                rerank_multiplier += 0.25
            if q_bigrams:
                section_toks = set(tokenize_bilingual(chunk.section))
                title_overlap = len(q_bigrams & section_toks) / len(q_bigrams)
                rerank_multiplier += 0.20 * title_overlap

            final_score = rrf * rerank_multiplier
            hits.append(
                RetrievalHit(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    section=chunk.section,
                    content=chunk.content,
                    final_score=final_score,
                    rrf_score=rrf,
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                    vector_score=float(vec_scores[idx]),
                )
            )

        hits.sort(key=lambda h: h.final_score, reverse=True)
        return hits[:top_k]
