"""Download the documentation corpus.

Defaults to the official ROS 2 documentation (Apache-2.0), which is a good RAG
test bed: it is large, genuinely technical, full of exact symbol names, and
open, so the index can be rebuilt by anyone who clones this repo.

    python -m scripts.fetch_corpus
    python -m scripts.fetch_corpus --repo https://github.com/... --dest data/raw
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = "https://github.com/ros2/ros2_documentation.git"
DEFAULT_SUBDIR = "source"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument(
        "--subdir",
        default=DEFAULT_SUBDIR,
        help="Folder inside the repo that holds the docs.",
    )
    parser.add_argument("--dest", default="data/raw")
    parser.add_argument("--force", action="store_true", help="Re-download if present.")
    args = parser.parse_args()

    dest = Path(args.dest)
    if dest.exists() and not args.force:
        n = sum(1 for _ in dest.rglob("*.rst")) + sum(1 for _ in dest.rglob("*.md"))
        print(f"{dest} already exists with {n} doc files. Use --force to re-download.")
        return 0

    tmp = Path("data/_clone_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)

    print(f"cloning {args.repo} ...")
    result = subprocess.run(
        ["git", "clone", "--depth", "1", args.repo, str(tmp)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        return 1

    source = tmp / args.subdir if args.subdir else tmp
    if not source.exists():
        print(f"subdir {args.subdir!r} not found in the repo", file=sys.stderr)
        return 1

    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(dest))
    shutil.rmtree(tmp, ignore_errors=True)

    n = sum(1 for _ in dest.rglob("*.rst")) + sum(1 for _ in dest.rglob("*.md"))
    print(f"corpus ready at {dest} ({n} doc files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
