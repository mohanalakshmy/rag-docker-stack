"""Download the public docs, chunk them, embed them and load them into Qdrant.

Usage:  python -m app.ingest
"""
import io
import tarfile
import time
from pathlib import Path

import httpx

from .chunking import Chunk, chunk_words
from .config import settings
from .retrieval import Retriever


def download_docs() -> list[tuple[str, str]]:
    """Return (relative_path, markdown_text) for every docs page."""
    cache = Path(settings.data_dir) / "docs"
    if not cache.exists() or not any(cache.rglob("*.md")):
        print(f"Downloading docs from {settings.docs_repo_tarball} ...")
        raw = httpx.get(settings.docs_repo_tarball, follow_redirects=True, timeout=300).content
        cache.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
            for member in tar.getmembers():
                parts = Path(member.name).parts
                rel = Path(*parts[1:]) if len(parts) > 1 else None
                if rel is None or not member.isfile() or not str(rel).endswith(".md"):
                    continue
                if not str(rel).startswith(settings.docs_subdir + "/"):
                    continue
                target = cache / rel.relative_to(settings.docs_subdir)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
    return [(str(p.relative_to(cache)), p.read_text(encoding="utf-8")) for p in sorted(cache.rglob("*.md"))]


def build_chunks(docs: list[tuple[str, str]], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, text in docs:
        chunks.extend(chunk_words(text, source=path, size=size, overlap=overlap))
    return chunks


def main() -> None:
    t0 = time.perf_counter()
    r = Retriever()
    if r.client.collection_exists(settings.collection) and not settings.force_reindex:
        count = r.client.count(settings.collection).count
        print(f"Collection '{settings.collection}' already has {count} chunks. Skipping (set FORCE_REINDEX=true to rebuild).")
        return
    docs = download_docs()
    chunks = build_chunks(docs, settings.chunk_size, settings.chunk_overlap)
    print(f"{len(docs)} pages -> {len(chunks)} chunks (size={settings.chunk_size}, overlap={settings.chunk_overlap})")
    n = r.index(chunks)
    print(f"Indexed {n} chunks into '{settings.collection}' in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
