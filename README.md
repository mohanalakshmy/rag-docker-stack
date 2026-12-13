# One-Command RAG Stack in Docker

**Ask questions about the FastAPI documentation and get cited answers, with the whole stack (vector DB, local embeddings, API) started by one command. Comes with a small, reproducible study of what actually matters for retrieval quality.**

![Python](https://img.shields.io/badge/python-3.12-blue) ![Docker](https://img.shields.io/badge/docker-compose-2496ED) ![License](https://img.shields.io/badge/license-MIT-green) ![Status](https://img.shields.io/badge/experiments-in%20progress-orange)

---

## The problem

Retrieval-Augmented Generation (RAG) is how most real LLM products answer questions over private or fast-changing documents. Two things make RAG hard in practice:

1. **It is painful to run.** A typical RAG app needs a vector database, an embedding model, and an API server. Getting them to start in the right order, cache large models, and stay within a memory budget is real engineering work.
2. **Its design choices are often guessed.** Teams pick a chunk size, an embedding model and a search method by habit. Each choice changes accuracy, latency and cost, but these trade-offs are rarely measured on the same corpus.

This project tackles both: a reproducible, measured Docker stack, plus a controlled experiment on the main retrieval choices.

## Research question

> **On a real technical-documentation corpus, how do chunk size, embedding model size and hybrid (BM25 + dense) search trade off retrieval accuracy against latency and cost?**

Hypotheses I want to test:

- **H1.** Hybrid search beats dense-only search on questions that contain exact API names (for example `UploadFile`, `Depends`), and the gap is largest for the smallest embedding model.
- **H2.** Medium chunks (about 512 words) give the best accuracy per dollar. Small chunks lose context, and large chunks raise the LLM input cost without improving recall.
- **H3.** A larger embedding model improves recall less than adding hybrid search does, while costing more in indexing time and memory.

## Architecture

```mermaid
flowchart LR
    U[User / curl] -->|POST /ask| API[FastAPI app<br/>multi-stage slim image]
    API -->|embed question| OL[Ollama<br/>local embedding model]
    API -->|dense search| QD[(Qdrant<br/>vector DB)]
    API -->|BM25 keyword search| BM[In-memory BM25]
    QD --> F{Reciprocal Rank<br/>Fusion}
    BM --> F
    F -->|top-k chunks| API
    API -->|question + context| CL[Claude API]
    CL -->|cited answer| API

    subgraph startup ["Startup order in docker compose"]
      direction TB
      S1[qdrant + ollama healthy] --> S2[ollama-pull: download model once<br/>into cached volume] --> S3[ingest: download docs, chunk,<br/>embed, load Qdrant] --> S4[api: serve on :8000]
    end
```

| Component | Choice | Why |
|---|---|---|
| API | FastAPI + Uvicorn | Typed, fast, auto-generated docs at `/docs` |
| Vector DB | Qdrant | Open source, runs in one container, easy health check |
| Embeddings | Ollama (`nomic-embed-text` by default) | Free, local, and makes swapping models for the study trivial |
| Keyword search | BM25 (`rank-bm25`) fused with RRF | Simple, strong baseline for exact-term queries |
| Generation | Claude API (`claude-sonnet-5-5`, configurable) | High-quality grounded answers with citations |
| Corpus | FastAPI docs (Markdown, MIT licensed) | Public, real, about 100+ pages of technical text |

### Docker engineering details

- **Multi-stage, slim Dockerfile.** Dependencies are installed in a builder stage and only the virtualenv is copied to a `python:3.12-slim` runtime. Runs as a non-root user.
- **Model cache in a volume.** The embedding model is pulled once into the `ollama_models` volume, so later starts skip the download.
- **Health checks and start order.** Every long-running service has a health check, and `depends_on` conditions make each step wait for the one before.
- **Idempotent ingest.** If the collection already exists, ingest is skipped (set `FORCE_REINDEX=true` to rebuild).
- **Memory limit.** The API container is capped at 512 MB to keep resource use honest.

## Quickstart

**You need:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) and an [Anthropic API key](https://console.anthropic.com/).

```bash
git clone https://github.com/<your-username>/rag-docker-stack.git
cd rag-docker-stack
cp .env.example .env          # then open .env and paste your ANTHROPIC_API_KEY
docker compose up --build     # the one command
```

The first start downloads the embedding model and the docs, so it takes a few minutes. Later starts are much faster. When you see the `api` service is healthy, ask a question in a second terminal:

```bash
curl -X POST localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I declare a path parameter?"}'
```

Other useful endpoints:

- `GET /health` shows the status of the API, Qdrant and Ollama.
- `GET /search?q=cors&mode=dense` returns retrieval results only, without calling Claude.
- `http://localhost:8000/docs` opens interactive API docs in your browser.

Run the unit tests (no Docker needed): `pip install -r requirements-dev.txt && pytest`

## Project structure

```
rag-docker-stack/
├── app/
│   ├── main.py          # FastAPI endpoints: /health, /search, /ask
│   ├── retrieval.py     # Qdrant dense search, BM25, Reciprocal Rank Fusion
│   ├── embeddings.py    # Ollama embedding client
│   ├── chunking.py      # word-window chunking with overlap
│   ├── ingest.py        # download docs -> chunk -> embed -> index
│   └── config.py        # settings from environment variables
├── experiments/
│   ├── run_study.py     # the retrieval study
│   ├── config.yaml      # experiment grid
│   ├── qa_eval.jsonl    # question -> relevant page labels
│   └── results/         # CSV + Markdown outputs
├── scripts/
│   ├── measure_coldstart.sh
│   └── measure_memory.sh
├── tests/
├── Dockerfile
├── docker-compose.yml
└── .env.example         # copy to .env; the real .env is never committed
```

## Planned experiments

Status: **the stack and the experiment code are complete; results will be added here as runs finish.**

### Experiment 1: Retrieval study

| Factor | Levels |
|---|---|
| Chunk size (words) | 256, 512, 1024 (overlap 12.5%) |
| Embedding model | `all-minilm` (384-d), `nomic-embed-text` (768-d), `mxbai-embed-large` (1024-d) |
| Search | dense only, hybrid (dense + BM25 with RRF) |

That is 18 configurations, all on the same corpus and the same question set.

**Metrics**

- **Accuracy:** Recall@5 (is a correct page in the top 5?) and MRR@5 (how high is the first correct page?).
- **Latency:** p50 and p95 retrieval time per query, and total indexing time.
- **Cost:** embeddings are local, so they cost $0. The cost that changes is LLM input tokens per question, estimated from the retrieved context size, shown as USD per 1,000 queries.

**Evaluation set.** `experiments/qa_eval.jsonl` starts with 19 hand-written questions, each labelled with the docs page that answers it. I plan to grow it to 100+ questions, including paraphrased questions that avoid the exact API name, to test H1 fairly.

Run it with the stack up:

```bash
pip install -r requirements-dev.txt
QDRANT_URL=http://localhost:6333 OLLAMA_URL=http://localhost:11434 DATA_DIR=./data \
  python -m experiments.run_study --config experiments/config.yaml
```

**Results:** _to be added (`experiments/results/study.md`)._

### Experiment 2: Cold start and memory

| Measurement | How | Result |
|---|---|---|
| Cold start (empty volumes) to healthy API | `bash scripts/measure_coldstart.sh --cold` | _TBD_ |
| Warm start (cached model and index) | `bash scripts/measure_coldstart.sh` | _TBD_ |
| API image size | recorded by the same script | _TBD_ |
| Memory per container: idle, after ingest, under load | `bash scripts/measure_memory.sh <label>` | _TBD_ |

### Next steps

- Grow the evaluation set and add a paraphrase-only split.
- Add answer-level evaluation (faithfulness and correctness of Claude's answers, scored by a rubric).
- Try a reranker stage and compare it with hybrid search.

## What I learned

_To be written after the experiments: the most surprising trade-off, and what I would choose for a production system._

## License

MIT. The FastAPI documentation used as the corpus is also MIT licensed and is downloaded at run time, not stored in this repo.
