"""SPEC-03 Zero-Split-Brain OKF Corpus Adapter for VeriCite RAG.

Ingests Git-native OKF Markdown policies (`okf/**/*.md`) into `HybridIndex` using
normalized LF UTF-8 so `documents.sha256` matches `semantic-trust-plane`'s
`OKFConcept.doc_sha256` byte-for-byte.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vericite_rag.chunker import compute_sha256
from vericite_rag.index import HybridIndex

FIXTURE_SCHEMA = "semantic-trust-plane.knowledge-fixture.v1"


def resolve_semantic_trust_plane(repo_root: Path | str | None = None) -> dict[str, Any]:
    """Resolve sibling `semantic-trust-plane/src` so `.venv` pytest works without ModuleNotFoundError."""
    candidates: list[Path] = []
    if repo_root is not None:
        p = Path(repo_root).resolve()
        candidates.extend([p, p.parent / "semantic-trust-plane"])

    env_repo = os.getenv("SEMANTIC_TRUST_PLANE_REPO")
    if env_repo:
        candidates.append(Path(env_repo).resolve())

    # vericite-rag/src/vericite_rag/okf_adapter.py -> parents[3] is workspace root
    workspace_root = Path(__file__).resolve().parents[3]
    candidates.append(workspace_root / "semantic-trust-plane")

    cwd = Path.cwd().resolve()
    candidates.extend([cwd, cwd / "semantic-trust-plane", cwd.parent / "semantic-trust-plane"])

    resolved_root: Path | None = None
    src_path: Path | None = None
    for cand in candidates:
        src_dir = cand / "src"
        if (src_dir / "semantic_trust_plane").is_dir():
            resolved_root = cand
            src_path = src_dir
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            break

    if importlib.util.find_spec("semantic_trust_plane") is not None:
        try:
            mw_mod = importlib.import_module("semantic_trust_plane.middleware")
            return mw_mod.resolve_semantic_trust_plane(repo_root)
        except ModuleNotFoundError:
            pass

    remote_url = os.getenv("SEMANTIC_TRUST_PLANE_URL")
    return {
        "resolved": bool(resolved_root is not None or remote_url),
        "mode": "local" if resolved_root is not None else ("remote" if remote_url else "unavailable"),
        "repo_root": resolved_root,
        "src_path": src_path,
        "remote_url": remote_url,
        "package": None,
    }


def _resolve_okf_dir(okf_dir: str | Path) -> Path:
    path = Path(okf_dir).resolve()
    if path.name != "okf" and (path / "okf").is_dir():
        return path / "okf"
    return path


def _resolve_fixtures_dir(fixtures_dir: str | Path) -> Path:
    path = Path(fixtures_dir).resolve()
    if (path / "knowledge_packs").is_dir():
        return path / "knowledge_packs"
    if (path / "fixtures" / "knowledge_packs").is_dir():
        return path / "fixtures" / "knowledge_packs"
    return path


def _normalize_optional_scalar(val: str | None) -> str | None:
    if val is None:
        return None
    cleaned = val.strip()
    if cleaned.lower() in {"", "null", "none", "~"}:
        return None
    return cleaned


def _parse_frontmatter_scalars(raw: str) -> dict[str, str]:
    text = raw.replace("\r\n", "\n")
    if not text.startswith("---\n"):
        return {}
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "-")):
            continue
        if ":" in s:
            k, _, v = s.partition(":")
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta


@dataclass(frozen=True)
class IndexedOKFConcept:
    concept_id: str
    title: str
    okf_sha256: str
    ossie_model: str
    attestation_sha256: str
    chunk_count: int
    epistemic_class: str = "measured"
    execution_boundary: str = "read_only"
    source_repo: str | None = None


@dataclass(frozen=True)
class IndexedFixtureDocument:
    doc_id: str
    title: str
    doc_sha256: str
    concept_id: str
    source_repo: str | None = None
    epistemic_class: str = "measured"
    execution_boundary: str = "read_only"
    section: str = ""
    chunk_count: int = 0
    fixture_file: str = ""


class OKFCorpusAdapter:
    """Ingests OKF Markdown policy directories and knowledge fixtures into a HybridIndex."""

    def __init__(self, index: HybridIndex) -> None:
        self.index = index
        self.manifest: dict[str, IndexedOKFConcept] = {}
        self.fixture_manifest: dict[str, IndexedFixtureDocument] = {}

    def ingest_okf_directory(self, okf_dir: str | Path) -> list[IndexedOKFConcept]:
        target_dir = _resolve_okf_dir(okf_dir)
        files = sorted(target_dir.rglob("*.md")) if target_dir.exists() else []
        ingested: list[IndexedOKFConcept] = []
        for idx, md_path in enumerate(files):
            raw = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            meta = _parse_frontmatter_scalars(raw)
            concept_id = meta.get("id") or md_path.stem
            title = meta.get("title") or concept_id
            epistemic_class = _normalize_optional_scalar(meta.get("epistemic_class")) or "measured"
            execution_boundary = (
                _normalize_optional_scalar(meta.get("execution_boundary"))
                or _normalize_optional_scalar(meta.get("action_boundary"))
                or "read_only"
            )
            source_repo = _normalize_optional_scalar(meta.get("source_repo"))
            doc_sha = compute_sha256(raw)
            is_last = idx == len(files) - 1
            _, chunks, stored_sha = self.index.ingest_document(
                doc_id=concept_id,
                content=raw,
                title=title,
                rebuild_vectors=is_last,
            )
            assert stored_sha == doc_sha
            rec = IndexedOKFConcept(
                concept_id=concept_id,
                title=title,
                okf_sha256=stored_sha,
                ossie_model=meta.get("ossie_model", ""),
                attestation_sha256=meta.get("attestation_sha256", ""),
                chunk_count=len(chunks),
                epistemic_class=epistemic_class,
                execution_boundary=execution_boundary,
                source_repo=source_repo,
            )
            self.manifest[concept_id] = rec
            ingested.append(rec)
        return ingested

    def ingest_knowledge_fixtures(self, fixtures_dir: str | Path) -> dict[str, Any]:
        """Ingest `semantic-trust-plane.knowledge-fixture.v1` JSON packs into HybridIndex."""
        target_dir = _resolve_fixtures_dir(fixtures_dir)
        files = sorted(target_dir.rglob("*.json")) if target_dir.exists() else []

        pending_docs: list[dict[str, Any]] = []
        for json_path in files:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise TypeError(f"Fixture JSON root must be an object: {json_path}")
            schema = payload.get("schema")
            if schema != FIXTURE_SCHEMA:
                raise ValueError(
                    f"Unsupported fixture schema in {json_path}: "
                    f"expected {FIXTURE_SCHEMA!r}, got {schema!r}"
                )

            pack_source_repo = _normalize_optional_scalar(
                str(payload["source_repo"]) if payload.get("source_repo") is not None else None
            )
            pack_concept_id = str(payload.get("concept_id") or "")
            pack_epistemic = (
                _normalize_optional_scalar(
                    str(payload["epistemic_class"])
                    if payload.get("epistemic_class") is not None
                    else None
                )
                or "measured"
            )
            pack_exec_boundary = (
                _normalize_optional_scalar(
                    str(payload["execution_boundary"])
                    if payload.get("execution_boundary") is not None
                    else None
                )
                or "read_only"
            )

            raw_docs = payload.get("documents", [])
            if not isinstance(raw_docs, list):
                raise TypeError(f"Fixture 'documents' must be a list in {json_path}")

            for doc in raw_docs:
                if not isinstance(doc, dict):
                    raise TypeError(f"Fixture document entry must be an object in {json_path}")
                doc_id = str(doc.get("doc_id") or "").strip()
                if not doc_id:
                    raise ValueError(f"Fixture document missing 'doc_id' in {json_path}")
                if "content" not in doc or doc["content"] is None:
                    raise ValueError(f"Fixture document '{doc_id}' missing 'content' in {json_path}")

                normalized_content = str(doc["content"]).replace("\r\n", "\n")
                expected_sha = str(doc.get("doc_sha256") or "").strip().lower()
                actual_sha = compute_sha256(normalized_content)
                if not expected_sha or actual_sha != expected_sha:
                    raise ValueError(
                        f"DRIFT_BLOCKED: Fixture document '{doc_id}' SHA-256 mismatch "
                        f"(expected={expected_sha[:12]}, actual={actual_sha[:12]})"
                    )

                doc_source_repo = _normalize_optional_scalar(
                    str(doc["source_repo"]) if doc.get("source_repo") is not None else None
                ) or pack_source_repo
                doc_concept_id = str(doc.get("concept_id") or pack_concept_id)
                doc_epistemic = (
                    _normalize_optional_scalar(
                        str(doc["epistemic_class"])
                        if doc.get("epistemic_class") is not None
                        else None
                    )
                    or pack_epistemic
                )
                doc_exec_boundary = (
                    _normalize_optional_scalar(
                        str(doc["execution_boundary"])
                        if doc.get("execution_boundary") is not None
                        else None
                    )
                    or pack_exec_boundary
                )

                pending_docs.append(
                    {
                        "doc_id": doc_id,
                        "title": str(doc.get("title") or doc_id),
                        "content": normalized_content,
                        "doc_sha256": expected_sha,
                        "concept_id": doc_concept_id,
                        "source_repo": doc_source_repo,
                        "epistemic_class": doc_epistemic,
                        "execution_boundary": doc_exec_boundary,
                        "section": str(doc.get("section") or ""),
                        "fixture_file": json_path.name,
                    }
                )

        ingested_records: list[IndexedFixtureDocument] = []
        total_chunks = 0
        total_docs = len(pending_docs)
        for idx, item in enumerate(pending_docs):
            is_last = idx == total_docs - 1
            resolved_title, chunks, stored_sha = self.index.ingest_document(
                doc_id=item["doc_id"],
                content=item["content"],
                title=item["title"],
                rebuild_vectors=is_last,
            )
            assert stored_sha == item["doc_sha256"]
            total_chunks += len(chunks)
            rec = IndexedFixtureDocument(
                doc_id=item["doc_id"],
                title=resolved_title,
                doc_sha256=stored_sha,
                concept_id=item["concept_id"],
                source_repo=item["source_repo"],
                epistemic_class=item["epistemic_class"],
                execution_boundary=item["execution_boundary"],
                section=item["section"],
                chunk_count=len(chunks),
                fixture_file=item["fixture_file"],
            )
            self.fixture_manifest[rec.doc_id] = rec
            ingested_records.append(rec)

        return {
            "fixtures_dir": str(target_dir),
            "files_ingested": len(files),
            "documents_ingested": len(ingested_records),
            "chunks_indexed": total_chunks,
            "doc_sha256": {r.doc_id: r.doc_sha256 for r in ingested_records},
            "epistemic_classes": {r.doc_id: r.epistemic_class for r in ingested_records},
            "execution_boundaries": {r.doc_id: r.execution_boundary for r in ingested_records},
            "source_repos": {r.doc_id: r.source_repo for r in ingested_records},
            "concepts": {r.doc_id: r.concept_id for r in ingested_records},
            "documents": [asdict(r) for r in ingested_records],
        }

    def verify_corpus_parity(self, okf_dir: str | Path) -> dict[str, Any]:
        """Compare indexed `documents.sha256` against live `okf/**/*.md` files."""
        target_dir = _resolve_okf_dir(okf_dir)
        files = sorted(target_dir.rglob("*.md")) if target_dir.exists() else []

        live_concepts: dict[str, str] = {}
        epistemic_classes: dict[str, str] = {}
        execution_boundaries: dict[str, str] = {}
        source_repos: dict[str, str | None] = {}
        for md_path in files:
            raw = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            meta = _parse_frontmatter_scalars(raw)
            concept_id = meta.get("id") or md_path.stem
            live_concepts[concept_id] = compute_sha256(raw)
            epistemic_classes[concept_id] = (
                _normalize_optional_scalar(meta.get("epistemic_class")) or "measured"
            )
            execution_boundaries[concept_id] = (
                _normalize_optional_scalar(meta.get("execution_boundary"))
                or _normalize_optional_scalar(meta.get("action_boundary"))
                or "read_only"
            )
            source_repos[concept_id] = _normalize_optional_scalar(meta.get("source_repo"))

        rows = self.index.conn.execute("SELECT doc_id, sha256 FROM documents").fetchall()
        indexed_docs: dict[str, str] = {str(r["doc_id"]): str(r["sha256"]) for r in rows}

        drifted_concepts: list[str] = []
        missing_concepts: list[str] = []
        diagnostics: list[dict[str, Any]] = []

        for concept_id, live_sha in live_concepts.items():
            indexed_sha = indexed_docs.get(concept_id)
            if indexed_sha is None and concept_id in self.manifest:
                indexed_sha = self.manifest[concept_id].okf_sha256

            if indexed_sha is None:
                missing_concepts.append(concept_id)
                diagnostics.append(
                    {
                        "source": "vericite-rag",
                        "concept_id": concept_id,
                        "issue_type": "abstention",
                        "expected_okf_sha256": live_sha,
                        "actual_okf_sha256": None,
                        "epistemic_class": epistemic_classes[concept_id],
                        "execution_boundary": execution_boundaries[concept_id],
                        "source_repo": source_repos[concept_id],
                        "detail": (
                            f"OKF concept '{concept_id}' exists on disk ({live_sha[:12]}) "
                            "but is missing from VeriCite RAG index."
                        ),
                    }
                )
            elif indexed_sha != live_sha:
                drifted_concepts.append(concept_id)
                diagnostics.append(
                    {
                        "source": "vericite-rag",
                        "concept_id": concept_id,
                        "issue_type": "drift",
                        "expected_okf_sha256": live_sha,
                        "actual_okf_sha256": indexed_sha,
                        "epistemic_class": epistemic_classes[concept_id],
                        "execution_boundary": execution_boundaries[concept_id],
                        "source_repo": source_repos[concept_id],
                        "detail": (
                            f"Indexed doc_sha256 ({indexed_sha[:12]}) diverges from live OKF "
                            f"file ({live_sha[:12]}) for '{concept_id}'."
                        ),
                    }
                )

        parity_ok = len(drifted_concepts) == 0 and len(missing_concepts) == 0
        return {
            "parity_ok": parity_ok,
            "okf_dir": str(target_dir),
            "checked_concepts": len(live_concepts),
            "drifted_concepts": drifted_concepts,
            "missing_concepts": missing_concepts,
            "diagnostics": diagnostics,
            "live_manifest": dict(live_concepts),
            "indexed_manifest": {
                cid: indexed_docs[cid] for cid in live_concepts if cid in indexed_docs
            },
            "epistemic_classes": epistemic_classes,
            "execution_boundaries": execution_boundaries,
            "source_repos": source_repos,
        }

    def sync_okf_directory(self, okf_dir: str | Path) -> dict[str, Any]:
        """Re-ingest live `okf/**/*.md` files and return updated `doc_sha256` manifest."""
        target_dir = _resolve_okf_dir(okf_dir)
        records = self.ingest_okf_directory(target_dir)
        live_ids = {r.concept_id for r in records}
        for stale_id in list(self.manifest):
            if stale_id not in live_ids:
                del self.manifest[stale_id]
        manifest_map = {r.concept_id: r.okf_sha256 for r in records}
        return {
            "synced_count": len(records),
            "okf_dir": str(target_dir),
            "manifest": manifest_map,
            "doc_sha256": dict(manifest_map),
            "epistemic_classes": {r.concept_id: r.epistemic_class for r in records},
            "execution_boundaries": {r.concept_id: r.execution_boundary for r in records},
            "source_repos": {r.concept_id: r.source_repo for r in records},
            "concepts": [asdict(r) for r in records],
        }

    def get_manifest(self) -> dict[str, Any]:
        """Return the indexed OKF SHA-256, epistemic, and `source_repo` manifest."""
        concepts_list = [asdict(r) for r in self.manifest.values()]
        fixtures_list = [asdict(r) for r in self.fixture_manifest.values()]
        sha_map = {r.concept_id: r.okf_sha256 for r in self.manifest.values()}
        return {
            "count": len(concepts_list),
            "fixture_count": len(fixtures_list),
            "manifest": sha_map,
            "doc_sha256": dict(sha_map),
            "epistemic_classes": {r.concept_id: r.epistemic_class for r in self.manifest.values()},
            "execution_boundaries": {
                r.concept_id: r.execution_boundary for r in self.manifest.values()
            },
            "source_repos": {r.concept_id: r.source_repo for r in self.manifest.values()},
            "concepts": concepts_list,
            "fixtures": fixtures_list,
            "fixture_doc_sha256": {
                r.doc_id: r.doc_sha256 for r in self.fixture_manifest.values()
            },
            "fixture_epistemic_classes": {
                r.doc_id: r.epistemic_class for r in self.fixture_manifest.values()
            },
            "fixture_source_repos": {
                r.doc_id: r.source_repo for r in self.fixture_manifest.values()
            },
        }


def verify_corpus_parity(
    okf_dir: str | Path,
    index: HybridIndex | None = None,
) -> dict[str, Any]:
    """Verify corpus parity between live `okf/**/*.md` files and a HybridIndex."""
    idx = index if index is not None else HybridIndex(db_path=":memory:")
    return OKFCorpusAdapter(idx).verify_corpus_parity(okf_dir)


def sync_okf_directory(
    okf_dir: str | Path,
    index: HybridIndex | None = None,
) -> dict[str, Any]:
    """Re-ingest `okf/**/*.md` into `index` and return the updated `doc_sha256` manifest."""
    idx = index if index is not None else HybridIndex(db_path=":memory:")
    return OKFCorpusAdapter(idx).sync_okf_directory(okf_dir)
