"""Retrieval study: chunk size x embedding model x (dense | hybrid).

Run with the stack up (Qdrant on :6333, Ollama on :11434):
    QDRANT_URL=http://localhost:6333 OLLAMA_URL=http://localhost:11434 DATA_DIR=./data \
    python -m experiments.run_study --config experiments/config.yaml

Outputs experiments/results/study.csv and study.md.
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import httpx
import yaml

from app.config import settings
from app.ingest import build_chunks, download_docs
from app.retrieval import Retriever


def recall_at_k(sources: list[str], relevant: list[str]) -> float:
    return 1.0 if any(s in relevant for s in sources) else 0.0


def reciprocal_rank(sources: list[str], relevant: list[str]) -> float:
    for rank, s in enumerate(sources, start=1):
        if s in relevant:
            return 1.0 / rank
    return 0.0


def pull_model(model: str) -> None:
    print(f"  pulling {model} (cached after first time) ...")
    httpx.post(f"{settings.ollama_url}/api/pull", json={"model": model, "stream": False}, timeout=None).raise_for_status()


def percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments/config.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))

    qa = [json.loads(line) for line in open(cfg["eval_file"]) if line.strip()]
    docs = download_docs()
    k = cfg["top_k"]
    rows = []

    for model in cfg["embed_models"]:
        pull_model(model)
        for size in cfg["chunk_sizes"]:
            overlap = int(size * cfg["chunk_overlap_ratio"])
            chunks = build_chunks(docs, size, overlap)
            r = Retriever(collection=f"study_{model.replace('-', '_')}_{size}", embed_model=model)
            t0 = time.perf_counter()
            r.index(chunks)
            index_s = time.perf_counter() - t0
            print(f"[{model} | {size} words] indexed {len(chunks)} chunks in {index_s:.1f}s")

            for mode in cfg["search_modes"]:
                recalls, rrs, lat, ctx_words = [], [], [], []
                for item in qa:
                    t = time.perf_counter()
                    hits = r.search(item["question"], k=k, mode=mode)
                    lat.append((time.perf_counter() - t) * 1000)
                    sources = [h["source"] for h in hits]
                    recalls.append(recall_at_k(sources, item["relevant"]))
                    rrs.append(reciprocal_rank(sources, item["relevant"]))
                    ctx_words.append(sum(len(h["text"].split()) for h in hits))
                ctx_tokens = statistics.mean(ctx_words) * cfg["tokens_per_word"]
                row = {
                    "embed_model": model,
                    "chunk_size": size,
                    "mode": mode,
                    "n_chunks": len(chunks),
                    f"recall@{k}": round(statistics.mean(recalls), 3),
                    f"mrr@{k}": round(statistics.mean(rrs), 3),
                    "p50_ms": round(percentile(lat, 50), 1),
                    "p95_ms": round(percentile(lat, 95), 1),
                    "index_s": round(index_s, 1),
                    "ctx_tokens": round(ctx_tokens),
                    "usd_per_1k_queries": round(ctx_tokens * 1000 / 1e6 * cfg["claude_input_usd_per_mtok"], 2),
                }
                rows.append(row)
                print("   ", row)

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    header = "| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in row.values()) + " |\n" for row in rows)
    (out / "study.md").write_text(header + body)
    print(f"\nSaved {out/'study.csv'} and {out/'study.md'}")


if __name__ == "__main__":
    main()
