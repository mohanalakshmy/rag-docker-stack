"""FastAPI app: ask a question, get a Claude answer grounded in the docs."""
import time

import anthropic
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import settings
from .retrieval import Retriever

app = FastAPI(title="One-Command RAG Stack", version="0.1.0")
_retriever: Retriever | None = None


def retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int | None = None
    mode: str | None = None  # "dense" or "hybrid"


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    timings_ms: dict[str, float]
    usage: dict[str, int]


SYSTEM_PROMPT = (
    "You answer questions about the FastAPI documentation. Use only the context provided. "
    "If the answer is not in the context, say you don't know. Cite sources as [1], [2], ..."
)


@app.get("/health")
def health() -> dict:
    """Liveness + dependency check, used by the Docker health check."""
    status = {"api": "ok"}
    try:
        httpx.get(f"{settings.qdrant_url}/readyz", timeout=2).raise_for_status()
        status["qdrant"] = "ok"
    except Exception:
        status["qdrant"] = "down"
    try:
        httpx.get(f"{settings.ollama_url}/api/tags", timeout=2).raise_for_status()
        status["ollama"] = "ok"
    except Exception:
        status["ollama"] = "down"
    return status


@app.get("/search")
def search(q: str, top_k: int | None = None, mode: str | None = None) -> list[dict]:
    """Retrieval only (no LLM call). Useful for debugging and experiments."""
    return retriever().search(q, k=top_k, mode=mode)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not settings.anthropic_api_key:
        raise HTTPException(500, "ANTHROPIC_API_KEY is not set. Add it to your .env file.")

    t0 = time.perf_counter()
    hits = retriever().search(req.question, k=req.top_k, mode=req.mode)
    t1 = time.perf_counter()

    context = "\n\n".join(f"[{i + 1}] (source: {h['source']})\n{h['text']}" for i, h in enumerate(hits))
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    msg = client.messages.create(
        model=settings.claude_model,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.question}"}],
    )
    t2 = time.perf_counter()

    answer = "".join(block.text for block in msg.content if block.type == "text")
    return AskResponse(
        answer=answer,
        sources=[h["source"] for h in hits],
        timings_ms={"retrieval": (t1 - t0) * 1000, "generation": (t2 - t1) * 1000},
        usage={"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens},
    )
