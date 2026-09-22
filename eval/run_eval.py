"""Measure the pipeline against eval/questions.yaml.

    # retrieval only - no API key, no cost, runs in CI
    python -m eval.run_eval --retrieval-only

    # sweep configurations and print a comparison table
    python -m eval.run_eval --retrieval-only --sweep

    # full run including the LLM judge (needs OPENAI_API_KEY)
    GENERATION_BACKEND=openai python -m eval.run_eval

Metrics
-------
hit_rate@k  fraction of questions where a gold document appears in the top k.
            This is the ceiling on answer quality: if the fact was never
            retrieved, no prompt can produce it.
mrr         mean reciprocal rank - 1/position of the first gold document
            (1.0 if it was first, 0.5 if second...). Rewards ranking the right
            chunk higher, which hit_rate alone does not.
refusal     on negative questions, the fraction correctly answered
            "I don't know". This is the anti-hallucination metric.
faithful    judge score: every claim supported by the retrieved context.
correct     judge score: matches the reference answer.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from app.config import get_settings
from app.pipeline import RagPipeline
from eval.judge import (
    has_citation,
    judge_correctness,
    judge_faithfulness,
    looks_like_refusal,
)


@dataclass
class QuestionResult:
    question: str
    type: str
    hit: bool
    reciprocal_rank: float
    retrieved_sources: list[str]
    answer: str = ""
    faithful: int | None = None
    correct: int | None = None
    cited: bool | None = None
    latency: float = 0.0


def load_questions(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _first_gold_rank(hits, gold_sources: list[str]) -> int | None:
    """Position (1-based) of the first retrieved chunk from a gold document."""
    for rank, hit in enumerate(hits, start=1):
        if any(fragment in hit.chunk.source for fragment in gold_sources):
            return rank
    return None


def evaluate(
    pipeline: RagPipeline,
    questions: list[dict],
    top_k: int,
    retrieval_only: bool,
    judge_model: str,
    verbose: bool = True,
) -> tuple[dict, list[QuestionResult]]:
    results: list[QuestionResult] = []

    for item in questions:
        question = item["question"]
        gold = item.get("gold_sources") or []
        qtype = item.get("type", "semantic")

        started = time.time()
        retrieval = pipeline.search(question, top_k=top_k)
        rank = _first_gold_rank(retrieval.hits, gold) if gold else None

        result = QuestionResult(
            question=question,
            type=qtype,
            # A negative question has no gold document, so it cannot miss.
            hit=bool(rank) if gold else True,
            reciprocal_rank=1.0 / rank if rank else 0.0,
            retrieved_sources=[h.chunk.source for h in retrieval.hits],
            latency=time.time() - started,
        )

        if not retrieval_only:
            from app.generator import generate

            answer = generate(question, retrieval, pipeline.settings)
            result.answer = answer.text
            result.cited = has_citation(answer.text)
            result.latency = time.time() - started

            if qtype == "negative":
                # The only right answer is a refusal; no judge call needed.
                result.correct = int(looks_like_refusal(answer.text))
                result.faithful = result.correct
            else:
                result.faithful = judge_faithfulness(
                    answer.text, retrieval.as_context(), judge_model
                ).score
                result.correct = judge_correctness(
                    question, answer.text, item["reference"], judge_model
                ).score

        results.append(result)
        if verbose:
            mark = "PASS" if result.hit else "MISS"
            print(f"  [{mark}] {question[:62]}")

    answerable = [r for r in results if r.type != "negative"]
    negatives = [r for r in results if r.type == "negative"]

    summary = {
        "n_questions": len(results),
        f"hit_rate@{top_k}": round(
            sum(r.hit for r in answerable) / max(len(answerable), 1), 3
        ),
        "mrr": round(
            statistics.mean([r.reciprocal_rank for r in answerable]) if answerable else 0,
            3,
        ),
        "p50_latency_s": round(statistics.median([r.latency for r in results]), 3),
    }
    if not retrieval_only:
        judged = [r for r in answerable if r.faithful is not None]
        summary["faithfulness"] = round(
            sum(r.faithful for r in judged) / max(len(judged), 1), 3
        )
        summary["correctness"] = round(
            sum(r.correct for r in judged) / max(len(judged), 1), 3
        )
        summary["citation_rate"] = round(
            sum(bool(r.cited) for r in judged) / max(len(judged), 1), 3
        )
        if negatives:
            summary["refusal_rate"] = round(
                sum(r.correct for r in negatives) / len(negatives), 3
            )
    return summary, results


def run_sweep(questions: list[dict], top_k: int, corpus: str, max_files: int | None):
    """Rebuild the index under several settings and compare.

    This is the part that turns a demo into evidence: it shows WHICH choices
    matter and by how much, instead of asserting that the defaults are good.
    """
    configurations = [
        {"chunk_size": 120, "chunk_overlap": 20, "retrieval_mode": "vector"},
        {"chunk_size": 200, "chunk_overlap": 40, "retrieval_mode": "vector"},
        {"chunk_size": 400, "chunk_overlap": 80, "retrieval_mode": "vector"},
        {"chunk_size": 200, "chunk_overlap": 40, "retrieval_mode": "bm25"},
        {"chunk_size": 200, "chunk_overlap": 40, "retrieval_mode": "hybrid"},
        {"chunk_size": 200, "chunk_overlap": 0, "retrieval_mode": "hybrid"},
    ]

    rows = []
    for config in configurations:
        settings = get_settings()
        for key, value in config.items():
            setattr(settings, key, value)

        pipeline = RagPipeline.build_from_directory(
            corpus, settings=settings, max_files=max_files, verbose=False
        )
        summary, _ = evaluate(
            pipeline, questions, top_k, True, settings.judge_model, verbose=False
        )
        rows.append({**config, **summary})
        print(
            f"  size={config['chunk_size']:>3} overlap={config['chunk_overlap']:>3} "
            f"mode={config['retrieval_mode']:<7} "
            f"hit@{top_k}={summary[f'hit_rate@{top_k}']:.2f} mrr={summary['mrr']:.3f}"
        )

    print(f"\n| chunk_size | overlap | mode | hit_rate@{top_k} | mrr |")
    print("|---|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['chunk_size']} | {row['chunk_overlap']} | {row['retrieval_mode']} "
            f"| {row[f'hit_rate@{top_k}']:.2f} | {row['mrr']:.3f} |"
        )
    return rows


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="eval/questions.yaml")
    parser.add_argument("--corpus", default=settings.corpus_dir)
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip the LLM and the judge. No API key needed.",
    )
    parser.add_argument("--sweep", action="store_true", help="Compare configurations.")
    parser.add_argument("--out", default="eval/results.json")
    parser.add_argument(
        "--min-hit-rate",
        type=float,
        default=None,
        help="Exit non-zero below this hit rate. Use in CI as a quality gate.",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions)
    print(f"{len(questions)} questions from {args.questions}\n")

    if args.sweep:
        rows = run_sweep(questions, args.top_k, args.corpus, args.max_files)
        Path(args.out).write_text(json.dumps(rows, indent=2))
        return 0

    pipeline = RagPipeline.build_from_directory(
        args.corpus, settings=settings, max_files=args.max_files
    )
    print()
    summary, results = evaluate(
        pipeline,
        questions,
        args.top_k,
        args.retrieval_only,
        settings.judge_model,
    )

    print("\n--- summary ---")
    for key, value in summary.items():
        print(f"{key:>16}: {value}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {
                "config": {
                    "chunk_size": settings.chunk_size,
                    "chunk_overlap": settings.chunk_overlap,
                    "retrieval_mode": settings.retrieval_mode,
                    "embedding_backend": settings.embedding_backend,
                    "top_k": args.top_k,
                },
                "summary": summary,
                "results": [asdict(r) for r in results],
            },
            indent=2,
        )
    )
    print(f"\nwrote {args.out}")

    if args.min_hit_rate is not None:
        actual = summary[f"hit_rate@{args.top_k}"]
        if actual < args.min_hit_rate:
            print(f"FAIL: hit rate {actual} below threshold {args.min_hit_rate}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
