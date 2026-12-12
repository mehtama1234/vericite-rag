"""FastAPI service and zero-CDN Signal-Desk interactive RAG & Citation Provenance workbench."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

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
from vericite_rag.verifier import CitationVerifier

WEB_DIR = Path(__file__).resolve().parent / "web"
# Zero-CDN Signal-Desk workbench: static HTML/CSS/JS and self-hosted fonts packaged under web/.
SIGNAL_DESK_HTML = (WEB_DIR / "index.html").read_text(encoding="utf-8")


def create_app(
    db_path: str | Path | None = None,
    corpus_dir: str | Path | None = None,
    embedder_provider: str = "local",
) -> FastAPI:
    """Create and configure the VeriCite RAG FastAPI application."""
    resolved_db = db_path or os.getenv("VERICITE_DB_PATH", ":memory:")
    resolved_corpus = corpus_dir or os.getenv("VERICITE_CORPUS_DIR")

    index = HybridIndex(db_path=resolved_db, embedder_provider=embedder_provider)
    if index.stats()["chunks"] == 0:
        default_corpus = Path(resolved_corpus) if resolved_corpus else Path("corpus")
        if default_corpus.exists() and default_corpus.is_dir():
            index.ingest_directory(default_corpus)

    verifier = CitationVerifier(index)

    app = FastAPI(
        title="VeriCite RAG",
        version="0.1.0",
        description="Hybrid RAG with SQLite FTS5, dense cosine retrieval, RRF reranking, and span-level citation provenance.",
    )
    app.state.index = index
    app.state.verifier = verifier
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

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

    @app.get("/v1/eval", response_model=EvalReport)
    def evaluate() -> EvalReport:
        return run_eval_gate(index=index, mode="local")

    return app
