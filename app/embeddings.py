"""Embeddings served by a local Ollama container (free, no API key)."""
import httpx

from .config import settings


def embed(texts: list[str], model: str | None = None, batch_size: int = 32) -> list[list[float]]:
    model = model or settings.embed_model
    vectors: list[list[float]] = []
    with httpx.Client(base_url=settings.ollama_url, timeout=300) as client:
        for i in range(0, len(texts), batch_size):
            resp = client.post("/api/embed", json={"model": model, "input": texts[i:i + batch_size]})
            resp.raise_for_status()
            vectors.extend(resp.json()["embeddings"])
    return vectors
