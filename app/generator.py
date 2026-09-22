"""STEP 5 of RAG: write the answer from the retrieved chunks.

The prompt does three jobs, and each one is there for a reason:

1. "Answer only from the context" - without this the model happily falls back
   on what it half-remembers from training, and you get plausible, confidently
   wrong answers that are hard to spot.
2. "Say you don't know if the context is not enough" - gives the model a legal
   way out, which is what actually stops it inventing things. A model with no
   escape hatch will guess.
3. "Cite the [n] of every chunk you used" - the citation makes the answer
   checkable by a human, and it is what the faithfulness evaluation scores.

Note what this step canNOT fix: if retrieval missed the right chunk, the honest
answer here is "I don't know". That is correct behaviour, and it is why the
eval measures retrieval separately.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.retriever import RetrievalResult

SYSTEM_PROMPT = """You are a documentation assistant. You answer questions \
using ONLY the context passages provided by the user.

Rules:
- Use only facts stated in the context. Do not add outside knowledge.
- If the context does not contain the answer, reply exactly: \
"I don't know based on the provided documentation."
- Cite the passage numbers you used, like [1] or [2][3], right after the \
sentence they support.
- Be concise and concrete. Prefer the exact command, flag or symbol name from \
the context over a paraphrase.
"""

USER_TEMPLATE = """Context passages:

{context}

Question: {question}

Answer:"""


@dataclass
class Answer:
    text: str
    citations: list[dict]
    retrieval_mode: str
    n_chunks: int

    def to_dict(self) -> dict:
        return {
            "answer": self.text,
            "citations": self.citations,
            "retrieval_mode": self.retrieval_mode,
            "n_chunks_used": self.n_chunks,
        }


def build_messages(question: str, retrieval: RetrievalResult) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                context=retrieval.as_context(), question=question
            ),
        },
    ]


def _citations(retrieval: RetrievalResult) -> list[dict]:
    return [
        {
            "n": i,
            "source": hit.chunk.source,
            "heading": hit.chunk.heading,
            "score": round(hit.score, 4),
        }
        for i, hit in enumerate(retrieval.hits, start=1)
    ]


def generate(question: str, retrieval: RetrievalResult, settings) -> Answer:
    """Produce the final answer.

    With GENERATION_BACKEND=echo no LLM is called and the retrieved passages are
    returned as-is. That mode exists so you can run, test and demo the whole
    service - and measure retrieval quality - without an API key or any cost.
    """
    citations = _citations(retrieval)

    if not retrieval.hits:
        return Answer(
            text="I don't know based on the provided documentation.",
            citations=[],
            retrieval_mode=retrieval.mode,
            n_chunks=0,
        )

    if settings.generation_backend == "echo":
        preview = "\n\n".join(
            f"[{i}] {hit.chunk.heading or hit.chunk.source}\n{hit.chunk.text[:400]}"
            for i, hit in enumerate(retrieval.hits, start=1)
        )
        return Answer(
            text=f"(echo mode - no LLM called)\n\n{preview}",
            citations=citations,
            retrieval_mode=retrieval.mode,
            n_chunks=len(retrieval.hits),
        )

    from app.llm import chat

    text = chat(
        build_messages(question, retrieval),
        model=settings.chat_model,
        temperature=settings.temperature,
    )
    return Answer(
        text=text,
        citations=citations,
        retrieval_mode=retrieval.mode,
        n_chunks=len(retrieval.hits),
    )
