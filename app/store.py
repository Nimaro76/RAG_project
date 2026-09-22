"""STEP 3 of RAG: store the vectors and search them.

This is a vector database in about 120 lines of numpy. Real ones (Qdrant,
FAISS, pgvector) add approximate nearest-neighbour indexes, persistence and
filtering, but the core operation is exactly what you see here:

    scores = matrix @ query        # cosine similarity, because rows are unit length
    best   = argsort(scores)[-k:]  # take the top k

At this corpus size (tens of thousands of chunks) a brute-force matrix multiply
is fast enough - milliseconds - so an approximate index would only add
complexity and recall loss. Swap this class for a real database when the corpus
no longer fits in memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.chunking import Chunk


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    rank: int


class VectorStore:
    """An in-memory store of chunks plus their unit-length embedding vectors."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError(
                f"{len(chunks)} chunks but {vectors.shape[0]} vectors - they must match"
            )
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if len(self) else 0

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        """Return the top_k most similar chunks to the query vector."""
        if len(self) == 0:
            return []

        query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)

        # Both sides are unit length, so the dot product IS the cosine
        # similarity: 1.0 means identical direction, 0.0 means unrelated.
        scores = self.vectors @ query_vector

        k = min(top_k, len(self))
        # argpartition finds the k largest without sorting all of them (O(n)),
        # then we sort just those k.
        top_unsorted = np.argpartition(-scores, k - 1)[:k]
        top = top_unsorted[np.argsort(-scores[top_unsorted])]

        return [
            SearchHit(chunk=self.chunks[int(i)], score=float(scores[int(i)]), rank=rank)
            for rank, i in enumerate(top)
        ]

    # ---- persistence ----------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Write vectors (.npz) and chunk metadata (.jsonl) next to each other."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, vectors=self.vectors)
        with path.with_suffix(".jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(
                    json.dumps(
                        {
                            "text": chunk.text,
                            "source": chunk.source,
                            "heading": chunk.heading,
                            "chunk_index": chunk.chunk_index,
                            "metadata": chunk.metadata,
                        }
                    )
                    + "\n"
                )

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        path = Path(path)
        meta_path = path.with_suffix(".jsonl")
        if not path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"No index at {path}. Build one first: python -m scripts.ingest"
            )
        vectors = np.load(path)["vectors"]
        chunks: list[Chunk] = []
        with meta_path.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                chunks.append(Chunk(**row))
        return cls(chunks, vectors)


class BM25Index:
    """Classic keyword ranking, the other half of hybrid search.

    BM25 scores a document by how often the query's words appear in it, with
    two corrections:
      * rare words count for more than common ones (the idf term);
      * a word appearing 20 times is not 20x better than once (saturation, k1);
      * long documents are penalised so they do not win by sheer length (b).

    Why keep it when we have embeddings? Embeddings are bad at exact strings -
    error codes, flag names, API symbols like `rclcpp::QoS`. Keyword search
    nails those. Most production RAG systems run both.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        from app.embeddings import tokenize

        self.chunks = chunks
        self.k1 = k1
        self.b = b

        self._docs = [tokenize(f"{c.heading} {c.text}") for c in chunks]
        self._lengths = np.array([len(d) for d in self._docs], dtype=np.float32)
        self._avg_len = float(self._lengths.mean()) if len(self._docs) else 0.0

        # term -> {doc index: count}
        self._postings: dict[str, dict[int, int]] = {}
        for doc_id, tokens in enumerate(self._docs):
            for token in tokens:
                self._postings.setdefault(token, {})
                self._postings[token][doc_id] = self._postings[token].get(doc_id, 0) + 1

        self._n_docs = len(self._docs)

    def _idf(self, term: str) -> float:
        """Inverse document frequency: rare terms are more informative."""
        n_containing = len(self._postings.get(term, {}))
        if n_containing == 0:
            return 0.0
        return float(
            np.log(1.0 + (self._n_docs - n_containing + 0.5) / (n_containing + 0.5))
        )

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        from app.embeddings import tokenize

        if self._n_docs == 0:
            return []

        scores = np.zeros(self._n_docs, dtype=np.float32)
        for term in tokenize(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_id, freq in postings.items():
                length_norm = 1 - self.b + self.b * self._lengths[doc_id] / (
                    self._avg_len or 1.0
                )
                scores[doc_id] += idf * (freq * (self.k1 + 1)) / (
                    freq + self.k1 * length_norm
                )

        k = min(top_k, self._n_docs)
        top_unsorted = np.argpartition(-scores, k - 1)[:k]
        top = top_unsorted[np.argsort(-scores[top_unsorted])]
        return [
            SearchHit(chunk=self.chunks[int(i)], score=float(scores[int(i)]), rank=rank)
            for rank, i in enumerate(top)
            if scores[int(i)] > 0
        ]
