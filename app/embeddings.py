"""STEP 2 of RAG: turn text into vectors.

An embedding model maps a piece of text to a list of numbers (a vector), such
that texts with similar meaning land close together in that space. That is the
whole trick behind "semantic" search: instead of matching words, we compare
directions in a few hundred dimensions.

Three backends are provided, all behind the same tiny interface:

* HashEmbedder  - no model, no network. Deterministic bag-of-words hashing.
                  Not semantic at all, but perfect for unit tests and CI.
* LocalEmbedder - sentence-transformers, runs on your own GPU/CPU, free.
* OpenAIEmbedder- OpenAI or Azure OpenAI embedding endpoint.

Having three interchangeable backends is the point: it shows that the RAG
pipeline does not care where the vectors come from, and it lets the tests run
without any API key.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Shared by the hash embedder and BM25."""
    return _TOKEN.findall(text.lower())


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to length 1.

    Once all vectors have length 1, the cosine similarity between two of them
    is just their dot product. That makes search a single matrix multiply.
    """
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class Embedder(Protocol):
    """The only thing the rest of the pipeline needs from an embedding model."""

    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array of unit-length vectors."""
        ...


class HashEmbedder:
    """A dependency-free stand-in for a real embedding model.

    Each token is hashed to a bucket, and the vector counts tokens per bucket
    (the "hashing trick"). Two texts sharing many words get similar vectors.
    This captures word overlap, NOT meaning - "car" and "automobile" stay far
    apart. It exists so tests and CI never need a model download or API key.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, self._bucket(token)] += 1.0
        return l2_normalize(out)


class LocalEmbedder:
    """sentence-transformers running locally. Free, offline after first download."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "EMBEDDING_BACKEND=local needs sentence-transformers. "
                "Install it with: pip install -r requirements-local.txt"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True
        )
        return l2_normalize(vectors.astype(np.float32))


class OpenAIEmbedder:
    """OpenAI or Azure OpenAI embeddings.

    Set OPENAI_API_KEY for OpenAI, or AZURE_OPENAI_API_KEY plus
    AZURE_OPENAI_ENDPOINT for Azure. The client is created in app.llm so the
    Azure/OpenAI switch lives in exactly one place.
    """

    def __init__(self, model_name: str = "text-embedding-3-small") -> None:
        from app.llm import get_client

        self._client = get_client()
        self._model = model_name
        # Probe once so a bad key or model fails loudly at startup, not on the
        # first user request.
        probe = self._client.embeddings.create(model=model_name, input=["dimension probe"])
        self.dim = len(probe.data[0].embedding)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        # The API caps how much you can send per request, so batch.
        for start in range(0, len(texts), 128):
            batch = texts[start : start + 128]
            response = self._client.embeddings.create(model=self._model, input=batch)
            # The API may return items out of order; sort by index to be safe.
            for item in sorted(response.data, key=lambda d: d.index):
                vectors.append(item.embedding)
        return l2_normalize(np.asarray(vectors, dtype=np.float32))


def build_embedder(settings) -> Embedder:
    """Pick an embedder from settings.embedding_backend."""
    backend = settings.embedding_backend.lower()
    if backend == "hash":
        return HashEmbedder(dim=settings.hash_embedding_dim)
    if backend == "local":
        return LocalEmbedder(settings.local_embedding_model)
    if backend == "openai":
        return OpenAIEmbedder(settings.openai_embedding_model)
    raise ValueError(f"Unknown EMBEDDING_BACKEND: {settings.embedding_backend!r}")
