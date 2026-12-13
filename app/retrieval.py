"""Dense search (Qdrant) and hybrid search (dense + BM25, fused with RRF)."""
import re

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .config import settings
from .embeddings import embed

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: merge several ranked lists of ids into one."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, collection: str | None = None, embed_model: str | None = None):
        self.client = QdrantClient(url=settings.qdrant_url)
        self.collection = collection or settings.collection
        self.embed_model = embed_model or settings.embed_model
        self._chunks: list[dict] = []
        self._bm25: BM25Okapi | None = None

    # ---------- indexing ----------
    def index(self, chunks: list[Chunk]) -> int:
        vectors = embed([c.text for c in chunks], model=self.embed_model)
        dim = len(vectors[0])
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
        )
        points = [
            PointStruct(id=i, vector=v, payload={"text": c.text, "source": c.source, "index": c.index})
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i:i + 256])
        self._bm25 = None  # rebuild lazily
        return len(points)

    def _load_bm25(self) -> None:
        records, offset = [], None
        while True:
            batch, offset = self.client.scroll(self.collection, limit=1000, offset=offset, with_payload=True)
            records.extend(batch)
            if offset is None:
                break
        records.sort(key=lambda r: r.id)
        self._chunks = [{"id": r.id, **r.payload} for r in records]
        self._bm25 = BM25Okapi([tokenize(c["text"]) for c in self._chunks])

    # ---------- search ----------
    def dense(self, query: str, k: int) -> list[dict]:
        qvec = embed([query], model=self.embed_model)[0]
        hits = self.client.query_points(self.collection, query=qvec, limit=k, with_payload=True).points
        return [{"id": h.id, "score": h.score, **h.payload} for h in hits]

    def sparse(self, query: str, k: int) -> list[dict]:
        if self._bm25 is None:
            self._load_bm25()
        scores = self._bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self._chunks[i], "score": float(scores[i])} for i in top]

    def search(self, query: str, k: int | None = None, mode: str | None = None) -> list[dict]:
        k = k or settings.top_k
        mode = mode or settings.search_mode
        if mode == "dense":
            return self.dense(query, k)
        if mode != "hybrid":
            raise ValueError(f"unknown search mode: {mode}")
        dense_hits = self.dense(query, k * 4)
        sparse_hits = self.sparse(query, k * 4)
        by_id = {h["id"]: h for h in sparse_hits + dense_hits}
        fused = rrf([[h["id"] for h in dense_hits], [h["id"] for h in sparse_hits]])
        return [by_id[i] for i in fused[:k]]
