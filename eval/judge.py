"""LLM-as-a-Judge: use a model to score answers a script cannot score.

Exact-match scoring does not work for free text - "use ros2 param set" and
"you set it with the ros2 param set command" are the same answer. So a second
LLM call grades the first one.

Two things are judged, and keeping them apart is the important part:

* faithfulness - is every claim in the answer supported by the retrieved
  context? This is the hallucination check. It is scored WITHOUT showing the
  judge the reference answer, because an answer can be perfectly correct and
  still unfaithful (the model knew it from training, not from the context),
  and that is a bug you want to see.

* correctness  - does the answer match the reference? This is scored WITHOUT
  the context, so the judge cannot be talked into accepting a wrong answer by
  convincing-looking passages.

Known limits of this method, worth saying out loud in any interview:
judges are biased toward long, confident answers; they agree with human raters
roughly 80% of the time; and a judge from the same model family as the
generator tends to be generous to it. Treat the numbers as a regression signal
between runs, not as ground truth.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

FAITHFULNESS_PROMPT = """You are grading whether an ANSWER is fully supported \
by the CONTEXT it was given.

Score 1 if every factual claim in the answer appears in the context.
Score 0 if the answer states any fact that is not in the context, even if that \
fact is true in the real world.
An answer that says it does not know, when the context indeed lacks the \
information, scores 1.

CONTEXT:
{context}

ANSWER:
{answer}

Reply with JSON only: {{"score": 0 or 1, "reason": "one short sentence"}}"""

CORRECTNESS_PROMPT = """You are grading whether an ANSWER matches the \
REFERENCE answer to a question.

Score 1 if the answer conveys the same facts as the reference. Wording, extra \
detail and citation markers do not matter.
Score 0 if it contradicts the reference, or omits the key fact, or says it \
does not know when the reference gives an answer.

QUESTION:
{question}

REFERENCE:
{reference}

ANSWER:
{answer}

Reply with JSON only: {{"score": 0 or 1, "reason": "one short sentence"}}"""


@dataclass
class Judgement:
    score: int
    reason: str


def _parse(raw: str) -> Judgement:
    """Models sometimes wrap JSON in prose or code fences, so be forgiving."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return Judgement(score=0, reason=f"unparseable judge output: {raw[:80]}")
    try:
        data = json.loads(match.group(0))
        return Judgement(
            score=int(data.get("score", 0)), reason=str(data.get("reason", ""))[:200]
        )
    except (json.JSONDecodeError, ValueError):
        return Judgement(score=0, reason=f"unparseable judge output: {raw[:80]}")


def judge_faithfulness(answer: str, context: str, model: str) -> Judgement:
    from app.llm import chat

    raw = chat(
        [
            {
                "role": "user",
                "content": FAITHFULNESS_PROMPT.format(context=context, answer=answer),
            }
        ],
        model=model,
        temperature=0.0,
        max_tokens=150,
    )
    return _parse(raw)


def judge_correctness(
    question: str, answer: str, reference: str, model: str
) -> Judgement:
    from app.llm import chat

    raw = chat(
        [
            {
                "role": "user",
                "content": CORRECTNESS_PROMPT.format(
                    question=question, reference=reference, answer=answer
                ),
            }
        ],
        model=model,
        temperature=0.0,
        max_tokens=150,
    )
    return _parse(raw)


# --- checks that need no LLM at all --------------------------------------
# Run these first: they are free, instant and catch the most common failures.

REFUSAL_MARKERS = ("i don't know", "i do not know", "not contain", "cannot answer")


def looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def has_citation(answer: str) -> bool:
    return bool(re.search(r"\[\d+\]", answer))
