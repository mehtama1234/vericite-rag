"""FastAPI service and zero-CDN Signal-Desk interactive RAG & Citation Provenance workbench."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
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

WEB_DIR = Path(__file__).resolve().parent / "web"
# Zero-CDN Signal-Desk workbench: static HTML/CSS/JS and self-hosted fonts packaged under web/.
SIGNAL_DESK_HTML = (WEB_DIR / "index.html").read_text(encoding="utf-8")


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
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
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
