"""SPEC-03 Zero-Split-Brain OKF Corpus Adapter for VeriCite RAG.

Ingests Git-native OKF Markdown policies (`okf/**/*.md`) into `HybridIndex` using
normalized LF UTF-8 so `documents.sha256` matches `semantic-trust-plane`'s
`OKFConcept.doc_sha256` byte-for-byte.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vericite_rag.chunker import compute_sha256
from vericite_rag.index import HybridIndex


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
        if not s or s.startswith("#") or s.startswith("-"):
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

    def ingest_okf_directory(self, okf_dir: Path) -> list[IndexedOKFConcept]:
        files = sorted(okf_dir.rglob("*.md"))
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
