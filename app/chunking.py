"""Simple, dependency-free chunking used by both the app and the experiments."""
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    source: str
    index: int
    meta: dict = field(default_factory=dict)


def chunk_words(text: str, source: str, size: int = 512, overlap: int = 64) -> list[Chunk]:
    """Split text into windows of `size` words that overlap by `overlap` words."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start:start + size]
        chunks.append(Chunk(text=" ".join(window), source=source, index=i))
        if start + size >= len(words):
            break
    return chunks
