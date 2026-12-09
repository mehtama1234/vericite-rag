"""Tests for claim-to-span citation verifier, calibrated abstention, and CI eval gate."""

from pathlib import Path

import pytest

from vericite_rag.eval_gate import EVAL_SUITE, run_eval_gate
from vericite_rag.index import HybridIndex
from vericite_rag.models import EvalThresholds
from vericite_rag.verifier import ABSTAINED_TEXT, CitationVerifier, extract_claims

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


@pytest.fixture(scope="module")
def corpus_index() -> HybridIndex:
    idx = HybridIndex(db_path=":memory:")
    idx.ingest_directory(CORPUS_DIR)
    yield idx
    idx.close()


def test_extract_claims_strips_citation_markers() -> None:
    text = "SQLite bm25() returns negative scores [1]. RRF uses k=60 to merge ranked lists [2]."
    claims = extract_claims(text)
    assert len(claims) == 2
    assert "[1]" not in claims[0]
    assert "[2]" not in claims[1]


def test_grounded_answer_produces_verified_span_provenance(corpus_index: HybridIndex) -> None:
    verifier = CitationVerifier(corpus_index)
    resp = verifier.answer_and_verify("How does PKCE S256 derive code_challenge in RFC 7636?")
    assert resp.abstained is False
    assert resp.citation_precision >= 0.8
    assert len(resp.claims) >= 1

    # Verify every supported claim's character offsets match the stored source document
    for claim in resp.claims:
        assert claim.supported is True
        assert claim.provenance is not None
        raw_doc = corpus_index.get_document_content(claim.provenance.doc_id)
        assert raw_doc is not None
        sliced = raw_doc[claim.provenance.start_char : claim.provenance.end_char]
        assert len(sliced) > 0
        assert claim.evidence_excerpt[:40] in sliced


def test_calibrated_abstention_on_unanswerable_query(corpus_index: HybridIndex) -> None:
    verifier = CitationVerifier(corpus_index)
    resp = verifier.answer_and_verify(
        "What hydration percentage is recommended for San Francisco sourdough bread?"
    )
    assert resp.abstained is True
    assert resp.answer == ABSTAINED_TEXT
    assert resp.abstention_reason is not None


def test_verifier_flags_unsupported_fabricated_claim(corpus_index: HybridIndex) -> None:
    verifier = CitationVerifier(corpus_index)
    retrieved = corpus_index.search("RFC 9110 HTTP status codes", top_k=3)
    bogus_claim = "RFC 9110 mandates HTTP status code 999 for quantum teleportation retries."
    v = verifier.verify_claim(bogus_claim, retrieved, min_support=0.55)
    assert v.supported is False


def test_eval_gate_passes_locked_holdout_suite(corpus_index: HybridIndex) -> None:
    assert len(EVAL_SUITE) >= 20
    report = run_eval_gate(corpus_index, thresholds=EvalThresholds())
    assert report.total_cases == len(EVAL_SUITE)
    assert report.passed is True, f"Eval gate failed: {report.failures}"
    assert report.recall_at_k >= 0.85
    assert report.mrr >= 0.70
    assert report.ndcg_at_5 >= 0.75
    assert report.citation_precision >= 0.85
    assert report.abstention_accuracy >= 0.85


def test_eval_gate_fails_on_impossible_regression_threshold(corpus_index: HybridIndex) -> None:
    strict = EvalThresholds(min_mrr=1.01, min_recall_at_k=1.01)
    report = run_eval_gate(corpus_index, thresholds=strict)
    assert report.passed is False
    assert len(report.failures) >= 2
