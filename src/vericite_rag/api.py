"""FastAPI service and zero-CDN Signal-Desk interactive RAG & Citation Provenance workbench."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from vericite_rag.chunker import compute_sha256
from vericite_rag.eval_gate import run_eval_gate
from vericite_rag.index import HybridIndex
from vericite_rag.models import (
    EvalReport,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from vericite_rag.okf_adapter import (
    OKFCorpusAdapter,
    _parse_frontmatter_scalars,
    resolve_semantic_trust_plane,
)
from vericite_rag.verifier import CitationVerifier

SIGNAL_DESK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VeriCite RAG — Signal-Desk Provenance Workbench</title>
  <style>
    :root {
      --bg: #0c1015;
      --surface: #131922;
      --surface-2: #1a2230;
      --border: #263244;
      --text: #e6edf5;
      --muted: #8ea0b5;
      --accent: #f59e0b;
      --accent-soft: rgba(245, 158, 11, 0.14);
      --ok: #10b981;
      --ok-soft: rgba(16, 185, 129, 0.14);
      --warn: #ef4444;
      --warn-soft: rgba(239, 68, 68, 0.14);
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.5;
    }
    header {
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      padding: 14px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .badge-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--ok);
      box-shadow: 0 0 8px var(--ok);
    }
    .brand h1 {
      margin: 0;
      font-size: 16px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      font-weight: 700;
    }
    .brand span {
      font-family: var(--mono);
      font-size: 12px;
      color: var(--muted);
    }
    .status-strip {
      display: flex;
      gap: 12px;
      font-family: var(--mono);
      font-size: 12px;
    }
    .pill {
      padding: 4px 10px;
      border-radius: 4px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text);
    }
    .pill.ok { border-color: var(--ok); color: var(--ok); background: var(--ok-soft); }
    .pill.warn { border-color: var(--warn); color: var(--warn); background: var(--warn-soft); }
    .pill.accent { border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }
    main {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px 24px 48px;
      display: grid;
      grid-template-columns: 1.55fr 1fr;
      gap: 20px;
    }
    @media (max-width: 960px) {
      main { grid-template-columns: 1fr; }
    }
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px;
    }
    .panel-title {
      font-size: 12px;
      font-family: var(--mono);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--accent);
      margin: 0 0 12px 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .query-row {
      display: flex;
      gap: 10px;
    }
    input[type="text"], textarea, select {
      width: 100%;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 12px;
      font-family: var(--sans);
      font-size: 14px;
    }
    input:focus, textarea:focus {
      outline: none;
      border-color: var(--accent);
    }
    button {
      background: var(--accent);
      color: #0c1015;
      border: none;
      border-radius: 6px;
      padding: 10px 16px;
      font-weight: 700;
      font-size: 13px;
      cursor: pointer;
      white-space: nowrap;
    }
    button.secondary {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      font-weight: 600;
    }
    button:hover { opacity: 0.92; }
    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 10px;
    }
    .chip {
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
      font-size: 12px;
      padding: 4px 9px;
      border-radius: 4px;
      cursor: pointer;
    }
    .chip:hover { color: var(--text); border-color: var(--accent); }
    .answer-box {
      margin-top: 16px;
      padding: 14px 16px;
      border-radius: 6px;
      background: var(--bg);
      border-left: 3px solid var(--ok);
      font-size: 15px;
    }
    .answer-box.abstained {
      border-left-color: var(--warn);
      background: var(--warn-soft);
    }
    .meta-row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 10px;
      font-family: var(--mono);
      font-size: 12px;
      color: var(--muted);
    }
    .claim-card {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      margin-top: 10px;
    }
    .claim-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-family: var(--mono);
      font-size: 11px;
      margin-bottom: 6px;
    }
    .prov-line {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--accent);
      margin-top: 6px;
      word-break: break-all;
    }
    .excerpt {
      font-size: 12px;
      color: var(--muted);
      margin-top: 6px;
      padding-left: 10px;
      border-left: 2px solid var(--border);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-family: var(--mono);
      font-size: 12px;
      margin-top: 10px;
    }
    th, td {
      text-align: left;
      padding: 7px 8px;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-weight: 600; }
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 10px;
      margin-top: 10px;
    }
    .metric-card {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 12px;
    }
    .metric-label { font-family: var(--mono); font-size: 11px; color: var(--muted); }
    .metric-val { font-family: var(--mono); font-size: 20px; font-weight: 700; margin-top: 2px; }
    .stack { display: flex; flex-direction: column; gap: 20px; }
    .small { font-size: 12px; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="badge-dot" id="healthDot"></div>
      <div>
        <h1>VeriCite RAG // Signal Desk</h1>
        <span>SQLite FTS5 BM25 + Dense Cosine + RRF Reranker + Span Provenance</span>
      </div>
    </div>
    <div class="status-strip" id="statusStrip">
      <span class="pill">Loading index...</span>
    </div>
  </header>

  <main>
    <div class="stack">
      <section class="panel">
        <div class="panel-title">
          <span>01 // Grounded Query &amp; Citation Verifier</span>
          <span class="small">exact offset + sha256</span>
        </div>
        <div class="query-row">
          <input id="queryInput" type="text" placeholder="Ask a technical question about NIST AI RMF, OWASP LLM, RFC 9110, vLLM, FTS5, TLS 1.3..." />
          <button id="runQueryBtn" onclick="runQuery()">Verify &amp; Cite</button>
        </div>
        <div class="chips">
          <span class="chip" onclick="setQuery('What is the sign convention of SQLite FTS5 bm25() scores?')">FTS5 BM25 sign</span>
          <span class="chip" onclick="setQuery('How does vLLM eliminate GPU memory waste from reserving maximum sequence lengths?')">vLLM PagedAttention</span>
          <span class="chip" onclick="setQuery('Compare how HTTP safe idempotent methods in RFC 9110 relate to TLS 1.3 0-RTT replay safety requirements.')">Multi-hop: RFC 9110 + TLS 1.3</span>
          <span class="chip" onclick="setQuery('What is the Basel III minimum Common Equity Tier 1 capital ratio for global systemically important banks?')">Unanswerable (Abstention)</span>
        </div>
        <div id="answerContainer"></div>
      </section>

      <section class="panel">
        <div class="panel-title">
          <span>02 // Hybrid Retrieval Trace (FTS5 + Dense + RRF)</span>
          <span class="small">top-k candidates</span>
        </div>
        <div id="retrievalTable" class="small">Run a query to inspect BM25, Dense cosine, RRF, and cross-feature rerank scores.</div>
      </section>
    </div>

    <div class="stack">
      <section class="panel">
        <div class="panel-title">
          <span>03 // CI Eval Gate Snapshot</span>
          <button class="secondary" style="padding:4px 10px;font-size:11px;" onclick="loadEval()">Run Gate</button>
        </div>
        <div id="evalBox" class="small">Click "Run Gate" to execute the 24-query locked holdout benchmark.</div>
      </section>

      <section class="panel">
        <div class="panel-title">
          <span>04 // Live Document Ingest</span>
          <span class="small">POST /v1/ingest</span>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;">
          <input id="ingestDocId" type="text" placeholder="doc_id (e.g. runbook_cache_invalidation)" />
          <textarea id="ingestContent" rows="5" placeholder="# Document Title&#10;&#10;## Section&#10;Paste markdown content to chunk and index immediately..."></textarea>
          <button class="secondary" onclick="ingestDoc()">Index Document</button>
          <div id="ingestResult" class="small"></div>
        </div>
      </section>
    </div>
  </main>

  <script>
    function esc(str) {
      return String(str ?? "").replace(/[&<>"']/g, s => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[s]));
    }

    function setQuery(q) {
      document.getElementById("queryInput").value = q;
      runQuery();
    }

    async function loadHealth() {
      const res = await fetch("/health");
      const data = await res.json();
      document.getElementById("statusStrip").innerHTML = `
        <span class="pill ok">DOCS: ${data.documents}</span>
        <span class="pill ok">CHUNKS: ${data.chunks}</span>
        <span class="pill accent">FTS5: ${data.fts5_ready ? "READY" : "DEGRADED"}</span>
        <span class="pill">${esc(data.embedder)}</span>
      `;
    }

    async function runQuery() {
      const q = document.getElementById("queryInput").value.trim();
      if (!q) return;
      const box = document.getElementById("answerContainer");
      box.innerHTML = `<div class="small" style="margin-top:12px;">Running hybrid search &amp; claim verification...</div>`;

      const res = await fetch("/v1/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, top_k: 5 })
      });
      const data = await res.json();

      const statusPill = data.abstained
        ? `<span class="pill warn">ABSTAINED</span>`
        : `<span class="pill ok">GROUNDED</span>`;

      let claimsHtml = "";
      if (data.claims && data.claims.length) {
        claimsHtml = data.claims.map((c, i) => `
          <div class="claim-card">
            <div class="claim-head">
              <span>CLAIM #${i + 1} ${c.citation_index ? `[${c.citation_index}]` : ""}</span>
              <span class="pill ${c.supported ? "ok" : "warn"}">
                ${c.supported ? "SUPPORTED" : "UNSUPPORTED"} (${(c.support_score * 100).toFixed(1)}%)
              </span>
            </div>
            <div>${esc(c.claim)}</div>
            ${c.provenance ? `
              <div class="prov-line">
                ${esc(c.provenance.doc_id)} | ${esc(c.provenance.section)} | chars [${c.provenance.start_char}:${c.provenance.end_char}] | sha256:${esc(c.provenance.sha256.slice(0, 12))}
              </div>
              <div class="excerpt">${esc(c.evidence_excerpt)}</div>
            ` : ""}
          </div>
        `).join("");
      }

      box.innerHTML = `
        <div class="answer-box ${data.abstained ? "abstained" : ""}">
          ${esc(data.answer)}
        </div>
        <div class="meta-row">
          ${statusPill}
          <span>confidence=${data.confidence.toFixed(3)}</span>
          <span>citation_precision=${data.citation_precision.toFixed(3)}</span>
          <span>latency=${data.latency_ms.toFixed(1)}ms</span>
          ${data.abstention_reason ? `<span>reason=${esc(data.abstention_reason)}</span>` : ""}
        </div>
        ${claimsHtml}
      `;

      const rows = (data.retrieved || []).map((r, i) => `
        <tr>
          <td>[${i + 1}]</td>
          <td>${esc(r.chunk.doc_id)}<br/><span class="small">${esc(r.chunk.section)}</span></td>
          <td>${r.bm25_score.toFixed(2)}</td>
          <td>${r.dense_score.toFixed(3)}</td>
          <td>${r.rrf_score.toFixed(4)}</td>
          <td><strong>${r.rerank_score.toFixed(3)}</strong></td>
          <td>[${r.chunk.start_char}:${r.chunk.end_char}]</td>
        </tr>
      `).join("");

      document.getElementById("retrievalTable").innerHTML = `
        <table>
          <thead>
            <tr><th>#</th><th>Source / Section</th><th>BM25</th><th>Dense</th><th>RRF</th><th>Rerank</th><th>Offsets</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }

    async function loadEval() {
      const el = document.getElementById("evalBox");
      el.innerHTML = "Running 24-query locked holdout evaluation suite...";
      const res = await fetch("/v1/eval");
      const d = await res.json();
      el.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="pill ${d.passed ? "ok" : "warn"}">${d.passed ? "GATE PASSED" : "GATE FAILED"}</span>
          <span class="small">${d.total_cases} queries (${d.answerable_cases} ans / ${d.unanswerable_cases} unans)</span>
        </div>
        <div class="metric-grid">
          <div class="metric-card"><div class="metric-label">Recall@5</div><div class="metric-val">${(d.recall_at_k * 100).toFixed(1)}%</div></div>
          <div class="metric-card"><div class="metric-label">MRR</div><div class="metric-val">${d.mrr.toFixed(3)}</div></div>
          <div class="metric-card"><div class="metric-label">nDCG@5</div><div class="metric-val">${d.ndcg_at_5.toFixed(3)}</div></div>
          <div class="metric-card"><div class="metric-label">Citation Prec</div><div class="metric-val">${(d.citation_precision * 100).toFixed(1)}%</div></div>
          <div class="metric-card"><div class="metric-label">Abstention Acc</div><div class="metric-val">${(d.abstention_accuracy * 100).toFixed(1)}%</div></div>
          <div class="metric-card"><div class="metric-label">False Abstain</div><div class="metric-val">${(d.false_abstention_rate * 100).toFixed(1)}%</div></div>
        </div>
      `;
    }

    async function ingestDoc() {
      const doc_id = document.getElementById("ingestDocId").value.trim();
      const content = document.getElementById("ingestContent").value.trim();
      const out = document.getElementById("ingestResult");
      if (!doc_id || !content) {
        out.textContent = "Provide both doc_id and content.";
        return;
      }
      const res = await fetch("/v1/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_id, content })
      });
      const data = await res.json();
      out.textContent = `Indexed ${data.chunks_indexed} chunks for "${data.doc_id}" (sha256:${data.doc_sha256.slice(0, 12)}).`;
      loadHealth();
    }

    document.getElementById("queryInput").addEventListener("keydown", e => {
      if (e.key === "Enter") runQuery();
    });
    loadHealth();
  </script>
</body>
</html>
"""


class OKFSyncRequest(BaseModel):
    okf_dir: str | None = None


def _build_fallback_asgi_middleware(
    repo_root: Path | None,
    guarded_prefixes: tuple[str, ...] = ("/v1/",),
) -> type[Any]:
    """Pure-ASGI fallback when optional dependencies (e.g. PyYAML) are absent in `.venv`."""

    class FallbackPureASGITrustMiddleware:
        def __init__(self, app: Any) -> None:
            self.app = app

        def _verify_repo(self) -> tuple[bool, str, str]:
            if repo_root is None or not (repo_root / "okf").is_dir():
                return True, "", ""
            pairs: list[tuple[str, str]] = []
            for md_path in sorted((repo_root / "okf").rglob("*.md")):
                raw = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
                meta = _parse_frontmatter_scalars(raw)
                cid = meta.get("id") or md_path.stem
                expected = meta.get("attestation_sha256", "").strip().lower()
                ossie_rel = meta.get("ossie_model", "").strip()
                if not ossie_rel:
                    continue
                ossie_path = (repo_root / ossie_rel).resolve()
                if not ossie_path.exists():
                    return False, f"DRIFT_BLOCKED: Missing Ossie model {ossie_rel} for {cid}", ""
                actual = compute_sha256(ossie_path.read_text(encoding="utf-8").replace("\r\n", "\n"))
                if actual != expected:
                    return False, f"DRIFT_BLOCKED: {cid}: SHA-256 mismatch ({actual[:12]} != {expected[:12]})", ""
                pairs.append((cid, compute_sha256(raw)))
            if not pairs:
                return True, "", hashlib.sha256(b"EMPTY_OKF_CATALOG").hexdigest()
            if len(pairs) == 1:
                return True, "", pairs[0][1]
            digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()
            return True, "", digest

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                await self.app(scope, receive, send)
                return
            path = str(scope.get("path") or "")
            if guarded_prefixes and not any(path.startswith(p) for p in guarded_prefixes):
                await self.app(scope, receive, send)
                return
            ok, reason, okf_digest = self._verify_repo()
            if not ok:
                body = json.dumps({"status": "DRIFT_BLOCKED", "detail": reason, "path": path}).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": 409,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                            (b"x-semantic-trust-verified", b"false"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body, "more_body": False})
                return

            async def send_wrapper(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start":
                    headers = list(message.get("headers") or [])
                    existing = {k.lower() for k, _ in headers}
                    if b"x-semantic-trust-verified" not in existing:
                        headers.append((b"x-semantic-trust-verified", b"true"))
                    if b"x-okf-sha256" not in existing and okf_digest:
                        headers.append((b"x-okf-sha256", okf_digest.encode("ascii")))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, send_wrapper)

    return FallbackPureASGITrustMiddleware


def create_app(
    db_path: str | Path | None = None,
    corpus_dir: str | Path | None = None,
    embedder_provider: str = "local",
    trust_middleware: Any = None,
    okf_dir: str | Path | None = None,
    fixtures_dir: str | Path | None = None,
) -> FastAPI:
    """Create and configure the VeriCite RAG FastAPI application."""
    resolved_db = db_path or os.getenv("VERICITE_DB_PATH", ":memory:")
    resolved_corpus = corpus_dir or os.getenv("VERICITE_CORPUS_DIR")
    resolved_okf = okf_dir or os.getenv("VERICITE_OKF_DIR")
    resolved_fixtures = fixtures_dir or os.getenv("VERICITE_FIXTURES_DIR")

    index = HybridIndex(db_path=resolved_db, embedder_provider=embedder_provider)
    if index.stats()["chunks"] == 0:
        default_corpus = Path(resolved_corpus) if resolved_corpus else Path("corpus")
        if default_corpus.exists() and default_corpus.is_dir():
            index.ingest_directory(default_corpus)

    okf_adapter = OKFCorpusAdapter(index)
    if resolved_okf:
        okf_path = Path(resolved_okf)
        if okf_path.exists() and okf_path.is_dir():
            okf_adapter.ingest_okf_directory(okf_path)
    if resolved_fixtures:
        fixtures_path = Path(resolved_fixtures)
        if fixtures_path.exists() and fixtures_path.is_dir():
            okf_adapter.ingest_knowledge_fixtures(fixtures_path)

    verifier = CitationVerifier(index, okf_adapter=okf_adapter)

    app = FastAPI(
        title="VeriCite RAG",
        version="0.1.0",
        description="Hybrid RAG with SQLite FTS5, dense cosine retrieval, RRF reranking, and span-level citation provenance.",
    )
    app.state.index = index
    app.state.verifier = verifier
    app.state.okf_adapter = okf_adapter
    app.state.okf_dir = str(resolved_okf) if resolved_okf else None
    app.state.trust_middleware = None

    if trust_middleware is not None:
        if hasattr(trust_middleware, "create_fastapi_middleware"):
            app.add_middleware(trust_middleware.create_fastapi_middleware())
        elif isinstance(trust_middleware, type):
            app.add_middleware(trust_middleware)
        app.state.trust_middleware = trust_middleware
    elif (
        os.getenv("VERICITE_TRUST_MIDDLEWARE", "").lower() in {"1", "true", "yes"}
        or os.getenv("SEMANTIC_TRUST_PLANE_REPO")
        or os.getenv("SEMANTIC_TRUST_PLANE_URL")
    ):
        res = resolve_semantic_trust_plane()
        if res.get("resolved"):
            try:
                from semantic_trust_plane.middleware import (
                    SemanticMiddlewareConfig,
                    TrustPlaneMiddleware,
                )

                mw = TrustPlaneMiddleware(
                    SemanticMiddlewareConfig(
                        repo_root=res.get("repo_root"),
                        remote_url=res.get("remote_url"),
                    )
                )
                app.add_middleware(mw.create_fastapi_middleware())
                app.state.trust_middleware = mw
            except ModuleNotFoundError:
                repo_root = Path(res["repo_root"]) if res.get("repo_root") else None
                fallback_cls = _build_fallback_asgi_middleware(repo_root)
                app.add_middleware(fallback_cls)
                app.state.trust_middleware = fallback_cls

    def _resolve_target_okf_dir(explicit_dir: str | None = None) -> Path:
        candidate = explicit_dir or app.state.okf_dir
        if candidate:
            p = Path(candidate)
            if p.exists():
                return p
            raise HTTPException(status_code=404, detail=f"OKF directory not found: {candidate}")
        res = resolve_semantic_trust_plane()
        repo_root = res.get("repo_root")
        if repo_root is not None:
            p = Path(repo_root) / "okf"
            if p.exists():
                return p
        raise HTTPException(status_code=400, detail="OKF directory not configured or resolved.")

    @app.get("/", response_class=HTMLResponse)
    def workbench_ui() -> HTMLResponse:
        return HTMLResponse(content=SIGNAL_DESK_HTML)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        st = index.stats()
        return HealthResponse(
            status="ok",
            documents=st["documents"],
            chunks=st["chunks"],
            fts5_ready=st["fts5_ready"],
            embedder=st["embedder"],
            db_path=st["db_path"],
        )

    @app.post("/v1/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest) -> IngestResponse:
        title, chunks, doc_sha = index.ingest_document(
            doc_id=req.doc_id,
            content=req.content,
            title=req.title,
            rebuild_vectors=True,
        )
        st = index.stats()
        return IngestResponse(
            doc_id=req.doc_id,
            title=title,
            chunks_indexed=len(chunks),
            total_documents=st["documents"],
            total_chunks=st["chunks"],
            doc_sha256=doc_sha,
        )

    @app.post("/v1/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        try:
            return verifier.answer_and_verify(
                query=req.query,
                top_k=req.top_k,
                abstention_threshold=req.abstention_threshold,
                mode=req.mode,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/okf/sync")
    def sync_okf(
        payload: OKFSyncRequest | None = None,
        okf_dir: str | None = None,
    ) -> dict[str, Any]:
        req_dir = okf_dir or (payload.okf_dir if payload is not None else None)
        target = _resolve_target_okf_dir(req_dir)
        app.state.okf_dir = str(target)
        return okf_adapter.sync_okf_directory(target)

    @app.get("/v1/okf/parity")
    def okf_parity(okf_dir: str | None = None) -> dict[str, Any]:
        target = _resolve_target_okf_dir(okf_dir)
        return okf_adapter.verify_corpus_parity(target)

    @app.get("/v1/okf/manifest")
    def okf_manifest(okf_dir: str | None = None) -> dict[str, Any]:
        if okf_dir is not None:
            target = _resolve_target_okf_dir(okf_dir)
            if not okf_adapter.manifest or app.state.okf_dir != str(target):
                app.state.okf_dir = str(target)
                okf_adapter.sync_okf_directory(target)
        manifest = okf_adapter.get_manifest()
        manifest["okf_dir"] = app.state.okf_dir
        return manifest

    @app.get("/v1/eval", response_model=EvalReport)
    def evaluate() -> EvalReport:
        return run_eval_gate(index=index, mode="local")

    return app
