# VeriCite RAG

[![CI](https://github.com/mehtama1234/vericite-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mehtama1234/vericite-rag/actions/workflows/ci.yml)

[Portfolio Hub](https://mehtama1234.github.io/ai-engineering-portfolio/) · [Flagship Showcase](https://mehtama1234.github.io/ai-engineering-portfolio/flagships.html) · [12-Slide Deck](https://mehtama1234.github.io/ai-engineering-portfolio/deck.html) · [1-Page Brief](https://mehtama1234.github.io/ai-engineering-portfolio/one-pager.html) · [Live Production Mesh](https://github.com/mehtama1234/ai-platform-mesh)

Hybrid Retrieval-Augmented Generation engine combining **SQLite FTS5 BM25** lexical search, **dense cosine vector retrieval** (TF-IDF/SVD + signed feature hashing, with pluggable OpenAI embeddings), **Reciprocal Rank Fusion (RRF)**, cross-feature reranking, **exact character-offset span provenance**, **sentence-level claim-to-span citation verification**, **threshold-based abstention** (fixed, hand-set grounding weights; not statistically calibrated), and a **CI evaluation gate**.

## Architecture

```
Markdown Corpus (12 engineering & AI standards docs)
        │
        ▼
  HeadingChunker  ──► exact (doc_id, section, start_char, end_char, sha256)
        │
        ▼
   HybridIndex (SQLite)
   ├── Lexical: SQLite FTS5 (porter unicode61) + Okapi BM25
   └── Dense:   L2-normalized TF-IDF/SVD + hashed dense vectors (or OpenAI)
        │
        ▼
  Reciprocal Rank Fusion (k=60) + Cross-Feature Reranker
  (RRF + normalized BM25 + cosine + query coverage + phrase + heading alignment)
        │
        ▼
  CitationVerifier
  ├── Grounding confidence < threshold ──► ABSTAINED: insufficient grounded evidence
  └── Claim-to-span alignment ──► exact sub-span offsets + SHA-256 verification
```

### Core Modules (`src/vericite_rag/`)

- [`chunker.py`](src/vericite_rag/chunker.py): Heading-aware semantic/sliding-window chunker maintaining hierarchical section breadcrumbs (`H1 > H2 > H3`) and guaranteeing `source[start_char:end_char] == chunk.text` with SHA-256 digests.
- [`embeddings.py`](src/vericite_rag/embeddings.py): Zero-network `LocalHybridEmbedder` (256-dim signed feature hashing + corpus-fitted Truncated SVD via NumPy, persisted in SQLite `index_meta`) plus optional `OpenAIEmbedder`.
- [`index.py`](src/vericite_rag/index.py): Persistent SQLite store with real **FTS5** virtual table (`chunks_fts`), query sanitizer, dense cosine search, RRF (`1 / (60 + rank)`), and cross-feature reranker.
- [`verifier.py`](src/vericite_rag/verifier.py): Atomic claim extractor, claim-to-span citation verifier, threshold-based abstention detector (hand-set weights), and local / `--mode live-api` (`OPENAI_API_KEY`) answer synthesizer.
- [`eval_gate.py`](src/vericite_rag/eval_gate.py): 24-query fixed evaluation suite across lexical, semantic, multi-hop, and unanswerable categories (not an independent holdout: the local embedder's hand-written concept map in `embeddings.py` shares vocabulary with some of these queries); exits non-zero on metric regression for CI enforcement.
- [`api.py`](src/vericite_rag/api.py): FastAPI service (`GET /health`, `POST /v1/ingest`, `POST /v1/query`, `GET /v1/eval`) and a zero-CDN **Signal-Desk** interactive RAG & Citation Provenance workbench at `GET /`.
- [`cli.py`](src/vericite_rag/cli.py): Command-line interface (`index`, `query`, `eval-gate`, `serve`).

## Measured Evaluation Gate Results

Measured with `vericite-rag eval-gate --corpus corpus` (`mode=local`, 12 indexed documents / 69 chunks, 24 fixed evaluation queries: 18 answerable + 6 unanswerable; semantic scores may be optimistic because the local embedder's concept map overlaps this suite's vocabulary):

| Metric | Measured | Gate Threshold | Status |
| :--- | ---: | ---: | :---: |
| **Recall@5** | **0.9722** | >= 0.8500 | PASS |
| **MRR** | **1.0000** | >= 0.7000 | PASS |
| **nDCG@5** | **0.9785** | >= 0.7500 | PASS |
| **Citation Precision** | **0.9537** | >= 0.8500 | PASS |
| **Abstention Accuracy** | **1.0000** | >= 0.8500 | PASS |
| Unanswerable Abstain Rate | 1.0000 | — | — |
| False Abstain Rate | 0.0000 | — | — |

### Per-Category Breakdown

| Category | Cases | Recall@5 | MRR | nDCG@5 | Citation Precision | Abstention Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical` | 6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `semantic` | 6 | 1.0000 | 1.0000 | 1.0000 | 0.8611 | 1.0000 |
| `multi_hop` | 6 | 0.9167 | 1.0000 | 0.9355 | 1.0000 | 1.0000 |
| `unanswerable` | 6 | — | — | — | — | 1.0000 |

## Quickstart

### Install with `uv`

```bash
uv venv
uv pip install -e ".[dev]"
```

### Index the Corpus & Run Queries

```bash
# Build persistent SQLite FTS5 + dense vector index
vericite-rag index --corpus corpus --db vericite.sqlite

# Run a grounded query with exact span provenance
vericite-rag query "What is the sign convention of SQLite FTS5 bm25() scores?" --db vericite.sqlite

# Test threshold-based abstention on an out-of-corpus query
vericite-rag query "What is the Basel III minimum CET1 capital ratio?" --db vericite.sqlite

# Run the locked CI evaluation gate (exits 1 on regression)
vericite-rag eval-gate --corpus corpus

# Optional live OpenAI mode (requires OPENAI_API_KEY)
export OPENAI_API_KEY="sk-..."
vericite-rag eval-gate --corpus corpus --mode live-api
```

### Run the FastAPI Service & Signal-Desk Workbench

```bash
vericite-rag serve --corpus corpus --db vericite.sqlite --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the zero-CDN interactive workbench, or call the JSON API directly:

- `GET /health` — index document/chunk counts, FTS5 readiness, embedder info
- `POST /v1/ingest` — ingest a markdown document (`{"doc_id", "title?", "content"}`)
- `POST /v1/query` — grounded RAG query with verified claim spans (`{"query", "top_k", "abstention_threshold", "mode"}`); an abstained response makes no claims and currently reports `citation_precision` as `1.0`
- `GET /v1/eval` — execute the 24-query evaluation gate

### Run Tests

```bash
pytest -q
```

### Docker

```bash
docker build -t vericite-rag .
docker run -p 8000:8000 vericite-rag
```

## Corpus

The bundled `corpus/` directory contains 12 multi-section public-domain engineering and AI standards reference documents:

1. `nist_ai_rmf_1_0.md` — NIST AI Risk Management Framework (Govern, Map, Measure, Manage; 7 trustworthiness characteristics)
2. `owasp_llm_top10_2025.md` — OWASP Top 10 for LLM Applications (LLM01–LLM10)
3. `rfc9110_http_semantics.md` — RFC 9110 HTTP Semantics (safe/idempotent methods, status classes, ETag/If-Match, 429/Retry-After)
4. `vllm_pagedattention_architecture.md` — vLLM & PagedAttention (KV-cache paging, block tables, CoW, prefix caching, chunked prefill)
5. `sqlite_fts5_bm25_internals.md` — SQLite FTS5 & Okapi BM25 (tokenizers, negative BM25 sign convention, query sanitization)
6. `rag_evaluation_metrics_provenance.md` — Hybrid Retrieval, RRF (`k=60`), Recall@k/MRR/nDCG@k, span provenance & abstention
7. `oauth2_pkce_rfc7636.md` — OAuth 2.0 & PKCE (RFC 6749/7636, `S256` code challenge, refresh token rotation)
8. `opentelemetry_observability_spec.md` — OpenTelemetry (traces/metrics/logs, W3C `traceparent`, OTLP 4317/4318, head vs tail sampling)
9. `postgres_mvcc_wal_internals.md` — PostgreSQL MVCC, WAL, HOT updates, autovacuum & XID wraparound
10. `kubernetes_pod_scheduling_probes.md` — Kubernetes scheduling, CPU throttling vs OOMKill (137), startup/readiness/liveness probes, PDBs
11. `tls13_rfc8446_handshake.md` — TLS 1.3 (RFC 8446, 1-RTT, 0-RTT replay risk, ECDHE PFS, AEAD suites)
12. `transformer_flashattention_memory.md` — GPU HBM vs SRAM, FlashAttention IO-aware tiling & online softmax, prefill vs decode, GQA/MQA
