"""Wires the five steps together into one object.

    documents --chunk--> chunks --embed--> vectors --store--> index
                                                                |
    question ------------------------ embed + search ------------
                                                                |
                                          top-k chunks --prompt--> answer

Build time (ingest) and query time are deliberately separate: ingest is slow
and runs once, queries are fast and run constantly.
"""

from __future__ import annotations

import time
from pathlib import Path

from app.chunking import Chunk, chunk_documents
from app.config import Settings, get_settings
from app.embeddings import build_embedder
from app.generator import Answer, generate
from app.loaders import load_directory
from app.retriever import RetrievalResult, Retriever
from app.store import VectorStore


class RagPipeline:
    def __init__(self, store: VectorStore, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = store
        self.embedder = build_embedder(self.settings)
        self.retriever = Retriever(
            store=store,
            embedder=self.embedder,
            mode=self.settings.retrieval_mode,
            fusion_candidates=self.settings.fusion_candidates,
            min_score=self.settings.min_score,
        )

    # ---- build time -----------------------------------------------------

    @classmethod
    def build_from_directory(
        cls,
        corpus_dir: str | Path,
        settings: Settings | None = None,
        max_files: int | None = None,
        verbose: bool = True,
    ) -> RagPipeline:
        settings = settings or get_settings()
        started = time.time()

        documents = load_directory(corpus_dir, max_files=max_files)
        if verbose:
            print(f"loaded {len(documents)} documents from {corpus_dir}")

        chunks = chunk_documents(
            documents,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            filter_navigation=settings.filter_navigation,
        )
        if not chunks:
            raise RuntimeError(f"No chunks produced from {corpus_dir}")
        if verbose:
            print(f"created {len(chunks)} chunks (size={settings.chunk_size} words, "
                  f"overlap={settings.chunk_overlap})")

        embedder = build_embedder(settings)
        # Embedding is the slow part of ingest: one forward pass per chunk.
        vectors = embedder.embed([c.as_context() for c in chunks])
        if verbose:
            print(f"embedded {len(chunks)} chunks -> dim {vectors.shape[1]} "
                  f"in {time.time() - started:.1f}s")

        return cls(VectorStore(chunks, vectors), settings)

    @classmethod
    def load(cls, settings: Settings | None = None) -> RagPipeline:
        settings = settings or get_settings()
        return cls(VectorStore.load(settings.index_path), settings)

    @classmethod
    def from_chunks(
        cls, chunks: list[Chunk], settings: Settings | None = None
    ) -> RagPipeline:
        """Handy in tests: skip the filesystem and index chunks directly."""
        settings = settings or get_settings()
        embedder = build_embedder(settings)
        vectors = embedder.embed([c.as_context() for c in chunks])
        return cls(VectorStore(chunks, vectors), settings)

    def save(self, path: str | Path | None = None) -> None:
        self.store.save(path or self.settings.index_path)

    # ---- query time -----------------------------------------------------

    def search(self, question: str, top_k: int | None = None) -> RetrievalResult:
        return self.retriever.retrieve(question, top_k or self.settings.top_k)

    def ask(self, question: str, top_k: int | None = None) -> tuple[Answer, float]:
        started = time.time()
        retrieval = self.search(question, top_k)
        answer = generate(question, retrieval, self.settings)
        return answer, time.time() - started
