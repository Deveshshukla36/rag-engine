# rag-engine

**Live demo:** https://rag-engine-bpk9.onrender.com — ask questions about the sample documents, or upload your own. Free hosting: the first visit after 15 idle minutes takes about a minute to wake up.

Question answering over your own documents. Upload PDFs, Markdown or text. Every question
is matched against two indexes at once: BM25 for exact terms and MiniLM embeddings in
ChromaDB for meaning. The two rankings are merged with reciprocal rank fusion, and the top
passages go to Claude, which answers using only those passages and cites them as [n].
Answers are cached in Redis.

```
question ──► embed (micro-batched) ──► Chroma top-30 ─┐
         └─► BM25 top-30 ─────────────────────────────┴─► RRF ─► top-k passages ─► Claude ─► answer [n]
                                                                                        │
                                             Redis cache (normalised question, k, mode) ◄┘
```

## Run

```
pip install -r requirements.txt        # no PyTorch needed: MiniLM runs as ONNX
uvicorn rag.api:app --port 8001
```

Then open http://localhost:8001. On first start it indexes `sample_docs/`, which holds the write-up of the anomaly-pipeline project.

- **No API key:** answers are extractive. The service picks the best-matching sentences from the retrieved passages.
- **With Claude answers:** `ant auth login`, or set `ANTHROPIC_API_KEY`.

The model defaults to `claude-opus-5-5` at low effort. Change it with `LLM_MODEL` and `LLM_EFFORT`.

Docker (API + Redis):

```
docker compose up --build        # http://localhost:8000
```

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/ask` | `{"question", "k": 5, "mode": "hybrid" \| "vector" \| "bm25", "no_cache": false}` | answer, sources, timings, `cached` flag |
| POST | `/ingest` | multipart `file` (.pdf/.md/.txt) | chunks added |
| GET | `/sources` | | indexed documents, generator, cache backend |
| POST | `/cache/clear` | | |

## Design decisions

- **Hybrid retrieval with RRF, not weighted score sums.** BM25 and cosine scores are on
  different scales. RRF uses only rank positions, so it needs no tuning per corpus.
- **Micro-batched query embeddings.** Concurrent questions that arrive within 4 ms are
  embedded in one forward pass. Under 100 concurrent requests this halved client p50
  (1,294 → 584 ms, measured before the `localhost` fix below; 351–389 ms after it).
- **Normalised cache keys.** Case, extra whitespace and trailing punctuation are ignored, so
  "What is Redis?" and "what is redis" share one entry. The cache is cleared on every ingest,
  because new documents can change an answer.
- **orjson responses** skip FastAPI's `jsonable_encoder` on the hot path.
- **The extractive fallback** keeps the service usable and testable without an API key.

## Memory

Embeddings run on the ONNX export of all-MiniLM-L6-v2: the same model, with
vectors identical to sentence-transformers (cosine 1.000). The ONNX session has its
memory arena off and pads each batch only to its longest text, so the whole service
peaks at about 345 MB and fits a free 512 MB host. `EMBED_BACKEND=torch` (with
`requirements-torch.txt`) switches back to PyTorch.

## Measured

| What | Result | Command |
|---|---|---|
| 100 concurrent `/ask`, cold (extractive) | client p50 351–569 ms, p95 under 700 ms, 137–200 req/s | `python -m eval.load_test --n 100` |
| Same 100, all cache hits | client p50 124–287 ms: **44–68% lower** than cold, depending on background load | same |
| Test coverage | 91% (10 tests) | `python -m pytest --cov=rag` |
| Retrieval on SciFact (5,183 docs, 300 queries): nDCG@10 | BM25 0.667 · dense 0.642 · **hybrid 0.698 (+8.8% vs dense)** | `python -m eval.retrieval_eval --download scifact` |
| Same: Recall@10 / MRR@10 | hybrid 0.835 / 0.660 vs dense 0.780 / 0.601 | same |

All latency numbers come from one Windows laptop, with the load generator on the same
machine, and point at `127.0.0.1`. On Windows, `localhost` tries IPv6 first and adds about 210 ms to
every new connection; an earlier run that used it reported p50s roughly 250 ms too high. With Claude generating answers, the cold path is dominated by generation time
(seconds), so a cache hit saves far more than it does in extractive mode.

## Layout

```
rag/     store.py (chunking, Chroma, BM25, RRF), answer.py, cache.py, api.py
eval/    retrieval_eval.py (BEIR nDCG/Recall/MRR), load_test.py
web/     single-page UI
tests/   pytest
```
