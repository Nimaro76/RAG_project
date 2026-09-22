"""FastAPI service around the pipeline.

Design notes worth knowing for production work:

* The index is loaded ONCE at startup (lifespan), not per request. Loading it
  per request would dominate latency and blow up memory.
* Endpoints are thin: validate input, call the pipeline, shape the response.
  All the logic lives in app/, which is what makes it unit-testable without
  spinning up a server.
* /health reports whether the index is loaded, so a container orchestrator can
  tell "process is up" apart from "actually able to serve".
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
from app.pipeline import RagPipeline

state: dict = {"pipeline": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        state["pipeline"] = RagPipeline.load(settings)
    except Exception as exc:  # index missing or unreadable
        # Start anyway so /health can explain the problem instead of the
        # container crash-looping with no useful message.
        state["error"] = str(exc)
    yield
    state.clear()


app = FastAPI(
    title="RAG Docs Assistant",
    description="Question answering over a documentation corpus, with citations.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


def _pipeline() -> RagPipeline:
    pipeline = state.get("pipeline")
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=f"Index not loaded: {state.get('error')}",
        )
    return pipeline


@app.get("/health")
def health() -> dict:
    pipeline = state.get("pipeline")
    settings = get_settings()
    return {
        "status": "ok" if pipeline else "degraded",
        "index_loaded": pipeline is not None,
        "n_chunks": len(pipeline.store) if pipeline else 0,
        "embedding_backend": settings.embedding_backend,
        "retrieval_mode": settings.retrieval_mode,
        "generation_backend": settings.generation_backend,
        "error": state.get("error"),
    }


@app.post("/search")
def search(request: SearchRequest) -> dict:
    """Retrieval only - no LLM. Use this to debug why an answer went wrong."""
    result = _pipeline().search(request.query, request.top_k)
    return {
        "mode": result.mode,
        "hits": [
            {
                "rank": hit.rank,
                "score": round(hit.score, 4),
                "source": hit.chunk.source,
                "heading": hit.chunk.heading,
                "text": hit.chunk.text,
            }
            for hit in result.hits
        ],
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    answer, elapsed = _pipeline().ask(request.question, request.top_k)
    payload = answer.to_dict()
    payload["latency_seconds"] = round(elapsed, 3)
    return payload
