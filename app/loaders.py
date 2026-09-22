"""Read documentation files off disk into (source, text) pairs.

Kept separate from chunking so that adding a new input format (PDF, HTML,
Confluence export) means adding one function here and nothing else.
"""

from __future__ import annotations

import re
from pathlib import Path

SUPPORTED_SUFFIXES = {".rst", ".md", ".txt"}

# Directories that hold build output or boilerplate rather than documentation.
SKIP_DIRS = {"_build", "_static", "_templates", ".git", "node_modules", "__pycache__"}


def _strip_rst_markup(text: str) -> str:
    """Make .rst readable as plain prose.

    Roles like :doc:`Quality Guide <path>` become "Quality Guide", so the
    retrieved chunk reads naturally in the prompt instead of being full of
    Sphinx syntax the LLM has to see past.
    """
    text = re.sub(r":\w+:`([^`<]+?)(?:\s*<[^>]*>)?`", r"\1", text)
    text = re.sub(r"``([^`]+)``", r"`\1`", text)
    text = re.sub(r"\|\w+\|", "", text)  # substitution placeholders
    return text


def load_directory(
    root: str | Path, max_files: int | None = None
) -> list[tuple[str, str]]:
    """Walk a directory and return [(relative_path, text), ...]."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Corpus directory {root} does not exist. "
            "Run: python -m scripts.fetch_corpus"
        )

    documents: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(text.strip()) < 200:  # skip near-empty stubs
            continue

        if path.suffix.lower() == ".rst":
            text = _strip_rst_markup(text)

        documents.append((str(path.relative_to(root)), text))
        if max_files and len(documents) >= max_files:
            break

    return documents
