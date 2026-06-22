"""
CloudSync Support Agent — Hybrid Retrieval
Combines BM25 keyword search + semantic vector search via
Reciprocal Rank Fusion (RRF) for best-of-both-worlds retrieval.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional

import chromadb

from src.config import CHROMA_DIR, CONFIG, setup_logging
from src.documents import Chunk

logger = setup_logging()

COLLECTION_NAME = "cloudsync_kb"


# ── Embedders ───────────────────────────────────────────────────────────────

class TFIDFEmbedder:
    """Fallback embedder: scikit-learn TF-IDF → 384-dim dense vector."""

    DIM = 384

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np
        self._vec     = TfidfVectorizer(max_features=self.DIM, sublinear_tf=True, ngram_range=(1, 2))
        self._fitted  = False
        self._cache: Dict[str, List[float]] = {}
        self._np      = np
        logger.info("TFIDFEmbedder initialised (fallback)")

    @property
    def using_fallback(self) -> bool:
        return True

    def _fit(self, texts: List[str]) -> None:
        if not self._fitted:
            self._vec.fit(texts)
            self._fitted = True

    def embed(self, texts: List[str]) -> List[List[float]]:
        np  = self._np
        self._fit(texts)
        keys        = [hashlib.md5(t.encode()).hexdigest() for t in texts]
        missing_idx = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing_idx:
            mat = self._vec.transform([texts[i] for i in missing_idx]).toarray()
            for row_pos, i in enumerate(missing_idx):
                row  = mat[row_pos]
                vec  = np.zeros(self.DIM)
                ln   = min(len(row), self.DIM)
                vec[:ln] = row[:ln]
                norm = float(np.linalg.norm(vec)) or 1.0
                self._cache[keys[i]] = (vec / norm).tolist()
        return [self._cache[k] for k in keys]


class SentenceTransformerEmbedder:
    """Primary embedder: all-MiniLM-L6-v2 (384-dim), falls back to TFIDF."""

    def __init__(self) -> None:
        self._model: Optional[Any]            = None
        self._fallback: Optional[TFIDFEmbedder] = None
        self._cache: Dict[str, List[float]]   = {}
        self._load()

    def _load(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(CONFIG.embedding.model)
            logger.info("SentenceTransformer loaded (%s)", CONFIG.embedding.model)
        except Exception as exc:
            logger.warning("SentenceTransformer unavailable (%s). Using TF-IDF.", exc)
            self._fallback = TFIDFEmbedder()

    @property
    def using_fallback(self) -> bool:
        return self._fallback is not None

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self._fallback:
            return self._fallback.embed(texts)
        keys        = [hashlib.md5(t.encode()).hexdigest() for t in texts]
        missing_idx = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing_idx:
            vecs = self._model.encode(
                [texts[i] for i in missing_idx],
                convert_to_numpy=False,
                batch_size=32,
            )
            for i, vec in zip(missing_idx, vecs):
                self._cache[keys[i]] = vec.tolist() if hasattr(vec, "tolist") else list(vec)
        return [self._cache[k] for k in keys]


# ── BM25 Index ──────────────────────────────────────────────────────────────

class BM25Index:
    """
    Pure-Python BM25 implementation (no extra dependency).
    Used as the keyword-search leg of hybrid retrieval.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b  = b
        self._docs: List[str]       = []
        self._chunks: List[Chunk]   = []
        self._tok: List[List[str]]  = []
        self._idf: Dict[str, float] = {}
        self._avgdl: float          = 0.0

    def _tokenize(self, text: str) -> List[str]:
        import re
        return re.findall(r"\b\w+\b", text.lower())

    def build(self, chunks: List[Chunk]) -> None:
        import math, collections
        self._chunks = chunks
        self._tok    = [self._tokenize(c["text"]) for c in chunks]
        N            = len(self._tok)
        self._avgdl  = sum(len(t) for t in self._tok) / max(N, 1)
        df: Dict[str, int] = collections.Counter()
        for toks in self._tok:
            for term in set(toks):
                df[term] += 1
        self._idf = {
            term: math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        logger.info("BM25 index built over %d chunks", N)

    def query(self, text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        import collections
        if not self._chunks:
            return []
        query_toks = self._tokenize(text)
        scores: Dict[int, float] = collections.defaultdict(float)
        for term in query_toks:
            if term not in self._idf:
                continue
            idf = self._idf[term]
            for i, toks in enumerate(self._tok):
                tf = toks.count(term)
                if tf == 0:
                    continue
                dl    = len(toks)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                scores[i] += idf * (tf * (self.k1 + 1)) / denom

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        max_s  = ranked[0][1] if ranked else 1.0
        return [
            {**self._chunks[i], "score": round(s / max(max_s, 1e-9), 4), "bm25_rank": rank + 1}
            for rank, (i, s) in enumerate(ranked)
        ]


# ── Vector Store ────────────────────────────────────────────────────────────

class VectorStore:
    """ChromaDB persistent vector index with cosine similarity."""

    def __init__(self) -> None:
        self._client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self._embedder   = SentenceTransformerEmbedder()
        self._collection: Optional[Any] = None
        logger.info("VectorStore initialised")

    @staticmethod
    def _id(text: str, idx: int) -> str:
        return hashlib.md5(f"{idx}:{text[:50]}".encode()).hexdigest()[:16]

    def build_index(self, chunks: List[Chunk], force_rebuild: bool = False) -> None:
        try:
            names = [c.name for c in self._client.list_collections()]
            if COLLECTION_NAME in names and not force_rebuild:
                self._collection = self._client.get_collection(COLLECTION_NAME)
                logger.info("Using existing vector index (%d vectors)", self._collection.count())
                return
            if COLLECTION_NAME in names:
                self._client.delete_collection(COLLECTION_NAME)
            self._collection = self._client.create_collection(
                COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
            )
            if self._embedder.using_fallback:
                self._embedder.embed([c["text"] for c in chunks[:200]])

            batch = 100
            for i in range(0, len(chunks), batch):
                b        = chunks[i : i + batch]
                texts    = [c["text"] for c in b]
                embs     = self._embedder.embed(texts)
                ids      = [self._id(c["text"], i + j) for j, c in enumerate(b)]
                metas    = [{"source": c["source"], "section": c["section"], "page": c["page"]} for c in b]
                self._collection.add(ids=ids, embeddings=embs, documents=texts, metadatas=metas)
            logger.info("Vector index built (%d chunks)", len(chunks))
        except Exception as exc:
            logger.error("Vector index build error: %s", exc)
            raise

    def retrieve(self, query: str, top_k: int = CONFIG.retrieval.top_k) -> List[Dict[str, Any]]:
        if not self._collection:
            return []
        try:
            q_emb   = self._embedder.embed([query])
            results = self._collection.query(
                query_embeddings=q_emb, n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            hits: List[Dict[str, Any]] = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                hits.append({
                    "text":    doc,
                    "source":  meta["source"],
                    "section": meta["section"],
                    "page":    meta["page"],
                    "score":   round(1 - dist, 4),
                })
            return hits
        except Exception as exc:
            logger.error("Vector retrieval error: %s", exc)
            return []


# ── Hybrid Retrieval (RRF) ───────────────────────────────────────────────────

class HybridRetriever:
    """
    Fuses BM25 and vector results using Reciprocal Rank Fusion.
    RRF score = Σ  1 / (k + rank_i)  where k=60 (standard default).
    """

    RRF_K = 60

    def __init__(self, vector_store: VectorStore, bm25_index: BM25Index) -> None:
        self._vs   = vector_store
        self._bm25 = bm25_index

    def retrieve(
        self,
        query: str,
        top_k: int           = CONFIG.retrieval.top_k,
        vector_weight: float = CONFIG.retrieval.vector_weight,
        bm25_weight: float   = CONFIG.retrieval.bm25_weight,
    ) -> List[Dict[str, Any]]:
        fetch_k       = max(top_k * 3, 15)
        vector_hits   = self._vs.retrieve(query, top_k=fetch_k)
        bm25_hits     = self._bm25.query(query, top_k=fetch_k)

        # Build per-text score dict
        scores: Dict[str, float] = {}
        meta_map: Dict[str, Dict[str, Any]] = {}

        for rank, hit in enumerate(vector_hits, 1):
            key = hit["text"][:120]
            scores[key]   = scores.get(key, 0.0) + vector_weight / (self.RRF_K + rank)
            meta_map[key] = hit

        for rank, hit in enumerate(bm25_hits, 1):
            key = hit["text"][:120]
            scores[key]   = scores.get(key, 0.0) + bm25_weight / (self.RRF_K + rank)
            if key not in meta_map:
                meta_map[key] = hit

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        result: List[Dict[str, Any]] = []
        for key, rrf_score in ranked:
            hit          = dict(meta_map[key])
            hit["score"] = round(rrf_score * 10, 4)   # normalise to ~0-1 range
            result.append(hit)
        return result
