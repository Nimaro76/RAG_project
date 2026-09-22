"""Build the search index from the corpus.

    python -m scripts.ingest
    python -m scripts.ingest --chunk-size 300 --chunk-overlap 60 --out data/index_300.npz

Ingest is the slow, offline half of RAG. Run it whenever the documents change,
or whenever you change chunking or the embedding model - both invalidate the
index, because the stored vectors would no longer match what queries produce.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from app.config import get_settings
from app.pipeline import RagPipeline


def main() -> int:
    settings = get_settings()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=settings.corpus_dir)
    parser.add_argument("--out", default=settings.index_path)
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument(
        "--max-files", type=int, default=None, help="Index only the first N files."
    )
    args = parser.parse_args()

    settings.chunk_size = args.chunk_size
    settings.chunk_overlap = args.chunk_overlap

    print(f"embedding backend : {settings.embedding_backend}")
    started = time.time()

    pipeline = RagPipeline.build_from_directory(
        args.corpus, settings=settings, max_files=args.max_files
    )
    pipeline.save(args.out)

    out = Path(args.out)
    size_mb = (out.stat().st_size + out.with_suffix(".jsonl").stat().st_size) / 1e6
    print(
        f"saved {len(pipeline.store)} chunks to {out} "
        f"({size_mb:.1f} MB) in {time.time() - started:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
