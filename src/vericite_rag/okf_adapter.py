"""SPEC-03 Zero-Split-Brain OKF Corpus Adapter for VeriCite RAG.

Ingests Git-native OKF Markdown policies (`okf/**/*.md`) into `HybridIndex` using
normalized LF UTF-8 so `documents.sha256` matches `semantic-trust-plane`'s
`OKFConcept.doc_sha256` byte-for-byte.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vericite_rag.chunker import compute_sha256
from vericite_rag.index import HybridIndex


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


class OKFCorpusAdapter:
    """Ingests OKF Markdown policy directories into a VeriCite HybridIndex."""

    def __init__(self, index: HybridIndex) -> None:
        self.index = index
        self.manifest: dict[str, IndexedOKFConcept] = {}

    def ingest_okf_directory(self, okf_dir: str | Path) -> list[IndexedOKFConcept]:
        target_dir = _resolve_okf_dir(okf_dir)
        files = sorted(target_dir.rglob("*.md")) if target_dir.exists() else []
        ingested: list[IndexedOKFConcept] = []
        for idx, md_path in enumerate(files):
            raw = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            meta = _parse_frontmatter_scalars(raw)
            concept_id = meta.get("id") or md_path.stem
            title = meta.get("title") or concept_id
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
            )
            self.manifest[concept_id] = rec
            ingested.append(rec)
        return ingested

    def verify_corpus_parity(self, okf_dir: str | Path) -> dict[str, Any]:
        """Compare indexed `documents.sha256` against live `okf/**/*.md` files."""
        target_dir = _resolve_okf_dir(okf_dir)
        files = sorted(target_dir.rglob("*.md")) if target_dir.exists() else []

        live_concepts: dict[str, str] = {}
        for md_path in files:
            raw = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            meta = _parse_frontmatter_scalars(raw)
            concept_id = meta.get("id") or md_path.stem
            live_concepts[concept_id] = compute_sha256(raw)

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
            "concepts": [asdict(r) for r in records],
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
