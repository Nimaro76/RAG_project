"""STEP 4 of RAG: pick the chunks that should go into the prompt.

This is the step that decides whether your RAG system works. If the right chunk
is not retrieved here, no prompt engineering downstream can save the answer -
the LLM simply does not have the fact. That is why the evaluation in eval/
measures retrieval separately from answer quality.

Three modes:

* vector - embedding similarity only. Good at paraphrase and concepts.
* bm25   - keyword scoring only. Good at exact symbols, flags, error strings.
* hybrid - run both and merge with Reciprocal Rank Fusion (RRF).

RRF is worth understanding because it is the standard way to merge rankings
whose scores are not comparable (a cosine of 0.42 and a BM25 score of 11.3 mean
nothing to each other). RRF throws the scores away and uses only the positions:

    fused_score(chunk) = sum over retrievers of  1 / (k + rank_in_that_list)

with k ~ 60 by convention. A chunk ranked first by one retriever and missing
from the other still scores well; a chunk ranked highly by both wins.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.chunking import Chunk
from app.embeddings import Embedder
from app.store import BM25Index, SearchHit, VectorStore

RRF_K = 60


@dataclass
class RetrievalResult:
    hits: list[SearchHit]
    mode: str

    @property
    def chunks(self) -> list[Chunk]:
        return [h.chunk for h in self.hits]

    def as_context(self, max_chars: int = 8000) -> str:
        """Join the retrieved chunks into the context block for the prompt.

        max_chars is a cheap guard against overflowing the model's context
        window. Chunks are added best-first, so the cut only drops the weakest.
        """
        parts: list[str] = []
        used = 0
        for i, hit in enumerate(self.hits, start=1):
            block = f"[{i}] {hit.chunk.as_context()}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n".join(parts)


def reciprocal_rank_fusion(
    rankings: list[list[SearchHit]], k: int = RRF_K
) -> list[SearchHit]:
    """Merge several ranked lists into one. See the module docstring."""
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}

    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            chunk_id = hit.chunk.id
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
            by_id[chunk_id] = hit.chunk

    ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    return [
        SearchHit(chunk=by_id[chunk_id], score=score, rank=rank)
        for rank, (chunk_id, score) in enumerate(ordered)
    ]


class Retriever:
    """Holds the index and answers 'which chunks are relevant to this query?'."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        mode: str = "hybrid",
        fusion_candidates: int = 20,
        min_score: float = 0.0,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.mode = mode
        self.fusion_candidates = fusion_candidates
        self.min_score = min_score
        # BM25 is built from the same chunks, so the two retrievers always
        # agree on what a chunk id means.
        self.bm25 = BM25Index(store.chunks) if mode in ("bm25", "hybrid") else None

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        if self.mode == "vector":
            hits = self._vector(query, top_k)
        elif self.mode == "bm25":
            hits = self._bm25(query, top_k)
        elif self.mode == "hybrid":
            vector_hits = self._vector(query, self.fusion_candidates)
            keyword_hits = self._bm25(query, self.fusion_candidates)
            hits = reciprocal_rank_fusion([vector_hits, keyword_hits])[:top_k]
        else:
            raise ValueError(f"Unknown RETRIEVAL_MODE: {self.mode!r}")

        if self.min_score > 0:
            hits = [h for h in hits if h.score >= self.min_score]
        return RetrievalResult(hits=hits, mode=self.mode)

    def _vector(self, query: str, top_k: int) -> list[SearchHit]:
        # The query goes through the SAME embedding model as the documents.
        # Using a different model here is the single most common RAG bug:
        # the two vector spaces are unrelated and every result is noise.
        query_vector = self.embedder.embed([query])[0]
        return self.store.search(np.asarray(query_vector), top_k=top_k)

    def _bm25(self, query: str, top_k: int) -> list[SearchHit]:
        assert self.bm25 is not None
        return self.bm25.search(query, top_k=top_k)
