"""Black-box acceptance tests for Phase 4 M4 (`vericite-rag` OKF + centralized fixture parity)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from vericite_rag.api import create_app
from vericite_rag.index import HybridIndex
from vericite_rag.okf_adapter import OKFCorpusAdapter

SEMANTIC_REPO = Path(__file__).resolve().parents[2] / "semantic-trust-plane"


def _canon_sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def test_okf_adapter_parses_epistemic_and_source_repo_metadata(tmp_path: Path) -> None:
    okf_dir = tmp_path / "okf" / "knowledge"
    okf_dir.mkdir(parents=True)
    md = (
        "---\n"
        "id: concept.neuroflow_fnirs_eeg_icc\n"
        "title: NeuroFlow-FM Benchmark Boundary\n"
        "ossie_model: ossie/neuro_foundation_benchmarks.yaml\n"
        "attestation_sha256: " + ("a" * 64) + "\n"
        "epistemic_class: simulated\n"
        "execution_boundary: read_only\n"
        "source_repo: neuro-foundation-platform\n"
        "---\n\n"
        "# NeuroFlow-FM Simulated Benchmark\n\n"
        "TD-fNIRS + EEG trait subspace ICC(2,1) = 0.997 under subject_disjoint split.\n"
    )
    (okf_dir / "neuro.md").write_text(md, encoding="utf-8")

    idx = HybridIndex(":memory:")
    adapter = OKFCorpusAdapter(idx)
    recs = adapter.ingest_okf_directory(tmp_path / "okf")

    assert len(recs) == 1
    rec = recs[0]
    assert rec.epistemic_class == "simulated"
    assert rec.execution_boundary == "read_only"
    assert rec.source_repo == "neuro-foundation-platform"
    assert rec.okf_sha256 == _canon_sha256(md)

    parity = adapter.verify_corpus_parity(tmp_path / "okf")
    assert parity["parity_ok"] is True
    assert parity["epistemic_classes"]["concept.neuroflow_fnirs_eeg_icc"] == "simulated"
    assert parity["execution_boundaries"]["concept.neuroflow_fnirs_eeg_icc"] == "read_only"
    assert parity["source_repos"]["concept.neuroflow_fnirs_eeg_icc"] == "neuro-foundation-platform"


def test_ingest_knowledge_fixtures_matches_doc_sha256_byte_for_byte(tmp_path: Path) -> None:
    fixtures_dir = tmp_path / "fixtures" / "knowledge_packs"
    fixtures_dir.mkdir(parents=True)
    content = "# Knowledge Base Deduplication\r\n\r\nSeparates 46,706 unique docs from 3,193 duplicates.\n"
    doc_sha = _canon_sha256(content)
    fixture_payload = {
        "schema": "semantic-trust-plane.knowledge-fixture.v1",
        "source_repo": "knowledge-base",
        "concept_id": "concept.knowledge_base_unique_documents",
        "epistemic_class": "measured",
        "table": "fact_kb_documents",
        "documents": [
            {
                "doc_id": "kb-doc-001",
                "title": "Knowledge Base Deduplication Standard",
                "source_repo": "knowledge-base",
                "concept_id": "concept.knowledge_base_unique_documents",
                "epistemic_class": "measured",
                "section": "Deduplication",
                "content": content,
                "doc_sha256": doc_sha,
            }
        ],
        "rows": [{"collection": "notes", "unique_documents_count": 46706}],
    }
    (fixtures_dir / "knowledge_base_index.json").write_text(
        json.dumps(fixture_payload), encoding="utf-8"
    )

    idx = HybridIndex(":memory:")
    adapter = OKFCorpusAdapter(idx)
    ingested = adapter.ingest_knowledge_fixtures(fixtures_dir)
    assert len(ingested) >= 1

    row = idx.conn.execute(
        "SELECT doc_id, sha256 FROM documents WHERE doc_id = ?", ("kb-doc-001",)
    ).fetchone()
    assert row is not None
    assert row["sha256"] == doc_sha

    hits = idx.search("46,706 unique docs", top_k=3)
    assert len(hits) >= 1
    assert hits[0].chunk.doc_id == "kb-doc-001"


def test_api_okf_manifest_endpoint_reports_sha256_and_epistemic_metadata(tmp_path: Path) -> None:
    okf_dir = tmp_path / "okf" / "knowledge"
    okf_dir.mkdir(parents=True)
    md = (
        "---\n"
        "id: concept.nature_topics_reviewed_coverage\n"
        "title: Nature Topics Coverage\n"
        "ossie_model: ossie/nature_topics_ledger.yaml\n"
        "attestation_sha256: " + ("b" * 64) + "\n"
        "epistemic_class: policy_only\n"
        "execution_boundary: read_only\n"
        "source_repo: nature-topics\n"
        "---\n\n"
        "# Nature Topics Coverage Ledger\n"
    )
    (okf_dir / "nature.md").write_text(md, encoding="utf-8")

    app = create_app(db_path=":memory:", okf_dir=tmp_path / "okf")
    client = TestClient(app)

    resp = client.get("/v1/okf/manifest")
    assert resp.status_code == 200
    body = resp.json()
    serialized = json.dumps(body)
    assert "concept.nature_topics_reviewed_coverage" in serialized
    assert _canon_sha256(md) in serialized
    assert "policy_only" in serialized
    assert "nature-topics" in serialized
