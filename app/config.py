"""Central configuration, read from environment variables.

Everything that you might want to tune (chunk size, how many chunks to
retrieve, which embedding backend to use) lives here, so the rest of the code
never reads os.environ directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Settings:
    # ---- Chunking -------------------------------------------------------
    # How big each chunk is, measured in words. ~200 words is roughly
    # 250-300 tokens, which is a good default for documentation.
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 200))
    # How many words two neighbouring chunks share. Overlap stops a sentence
    # that straddles a chunk boundary from being lost to both chunks.
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 40))
    # Drop table-of-contents chunks that are just lists of page paths.
    # Off by default: on the ROS 2 corpus it measured WORSE. See the docstring
    # of chunking.is_navigation_noise and the README.
    filter_navigation: bool = field(
        default_factory=lambda: os.environ.get("FILTER_NAVIGATION", "") not in ("", "0")
    )

    # ---- Embeddings -----------------------------------------------------
    # "hash"   -> no dependencies, deterministic, used in tests/CI
    # "local"  -> sentence-transformers running on your machine (free)
    # "openai" -> OpenAI or Azure OpenAI embedding endpoint
    embedding_backend: str = field(
        default_factory=lambda: _env_str("EMBEDDING_BACKEND", "hash")
    )
    local_embedding_model: str = field(
        default_factory=lambda: _env_str(
            "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    openai_embedding_model: str = field(
        default_factory=lambda: _env_str(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
    )
    hash_embedding_dim: int = field(
        default_factory=lambda: _env_int("HASH_EMBEDDING_DIM", 512)
    )

    # ---- Retrieval ------------------------------------------------------
    # "vector" -> embeddings only
    # "bm25"   -> keyword scoring only
    # "hybrid" -> both, combined with reciprocal rank fusion
    retrieval_mode: str = field(
        default_factory=lambda: _env_str("RETRIEVAL_MODE", "hybrid")
    )
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    # How many candidates each retriever contributes before fusion.
    fusion_candidates: int = field(
        default_factory=lambda: _env_int("FUSION_CANDIDATES", 20)
    )
    # Chunks scoring below this are dropped. 0.0 keeps everything.
    min_score: float = field(default_factory=lambda: _env_float("MIN_SCORE", 0.0))

    # ---- Generation -----------------------------------------------------
    # "openai" -> real LLM call. "echo" -> no LLM, returns the retrieved text.
    # "echo" lets you run and test the whole service without an API key.
    generation_backend: str = field(
        default_factory=lambda: _env_str("GENERATION_BACKEND", "echo")
    )
    chat_model: str = field(default_factory=lambda: _env_str("CHAT_MODEL", "gpt-4o-mini"))
    judge_model: str = field(
        default_factory=lambda: _env_str("JUDGE_MODEL", "gpt-4o-mini")
    )
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.0))

    # ---- Paths ----------------------------------------------------------
    corpus_dir: str = field(default_factory=lambda: _env_str("CORPUS_DIR", "data/raw"))
    index_path: str = field(
        default_factory=lambda: _env_str("INDEX_PATH", "data/index.npz")
    )

    # ---- Observability --------------------------------------------------
    # Optional LangFuse tracing. Left off unless the keys are present.
    langfuse_enabled: bool = field(
        default_factory=lambda: bool(os.environ.get("LANGFUSE_PUBLIC_KEY"))
    )


def get_settings() -> Settings:
    """Build a fresh Settings object from the current environment."""
    return Settings()
