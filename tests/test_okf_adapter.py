"""Tests for SPEC-03 OKFCorpusAdapter zero-split-brain SHA-256 parity."""

from __future__ import annotations

import hashlib
from pathlib import Path

from vericite_rag.index import HybridIndex
from vericite_rag.okf_adapter import OKFCorpusAdapter


def test_okf_adapter_ingests_and_matches_canonical_sha256(tmp_path: Path) -> None:
    okf_dir = tmp_path / "okf" / "finance"
    okf_dir.mkdir(parents=True)
    md_text = (
        "---\n"
        "id: concept.net_revenue\n"
        "title: Net Revenue\n"
        "ossie_model: ossie/finance_revenue.yaml\n"
        "attestation_sha256: 1f83a4963528721e813cbae0eaf8f968229f8f9343b67f77a1147c14cce5b2ef\n"
        "---\n\n"
        "# Net Revenue (OKF Institutional Policy)\n\n"
        "## Mandatory Governance Rules\n"
        "Exclude internal test accounts and subtract customer refunds from gross revenue.\n"
    )
    (okf_dir / "net_revenue.md").write_text(md_text, encoding="utf-8")
    expected_sha = hashlib.sha256(md_text.encode("utf-8")).hexdigest()

    idx = HybridIndex(":memory:")
    adapter = OKFCorpusAdapter(idx)
    recs = adapter.ingest_okf_directory(tmp_path / "okf")

    assert len(recs) == 1
    assert recs[0].concept_id == "concept.net_revenue"
    assert recs[0].okf_sha256 == expected_sha
    assert recs[0].chunk_count >= 1

    hits = idx.search("exclude internal test accounts subtract refunds", top_k=3)
    assert len(hits) >= 1
    assert hits[0].chunk.doc_id == "concept.net_revenue"
