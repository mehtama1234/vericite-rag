"""Tests for SQLite FTS5 BM25, dense cosine retrieval, RRF fusion, and persistence."""

from pathlib import Path

import pytest

from vericite_rag.index import HybridIndex, sanitize_fts5_query

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


@pytest.fixture(scope="module")
def corpus_index() -> HybridIndex:
    idx = HybridIndex(db_path=":memory:")
    summary = idx.ingest_directory(CORPUS_DIR)
    assert summary["documents"] >= 10
    assert summary["chunks"] >= 25
    yield idx
    idx.close()


def test_fts5_query_sanitization_handles_punctuation_and_operators() -> None:
    raw = 'What does "If-None-Match" / bm25() return for 412: (error) -foo?'
    sanitized = sanitize_fts5_query(raw)
    assert sanitized
    # Must never contain unbalanced quotes
    assert sanitized.count('"') % 2 == 0


def test_fts5_bm25_lexical_retrieval_returns_positive_scores(corpus_index: HybridIndex) -> None:
    hits = corpus_index.search_lexical("SQLite FTS5 bm25 negative sign convention", top_k=5)
    assert len(hits) >= 1
    top_chunk_id, top_score = hits[0]
    assert top_chunk_id.startswith("sqlite_fts5_bm25_internals::")
    assert top_score > 0.0


def test_dense_cosine_retrieval_handles_semantic_paraphrase(corpus_index: HybridIndex) -> None:
    hits = corpus_index.search_dense(
        "eliminating GPU memory waste from reserving maximum sequence lengths", top_k=5
    )
    assert len(hits) >= 1
    top_docs = [cid.split("::")[0] for cid, _ in hits[:3]]
    assert "vllm_pagedattention_architecture" in top_docs


def test_hybrid_rrf_and_reranker_combines_signals(corpus_index: HybridIndex) -> None:
    results = corpus_index.search("RFC 9110 If-Match ETag 412 Precondition Failed", top_k=5)
    assert len(results) == 5
    assert results[0].chunk.doc_id == "rfc9110_http_semantics"
    assert results[0].rrf_score > 0.0
    assert results[0].rerank_score >= results[1].rerank_score
    assert results[0].lexical_rank is not None
    assert results[0].dense_rank is not None


def test_sqlite_persistence_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "persisted.sqlite"
    idx1 = HybridIndex(db_path=db_file)
    idx1.ingest_document(
        doc_id="custom_doc",
        content="# Custom Runbook\n\n## Failover\n\nPromote the standby replica when WAL lag exceeds 500 MB.\n",
    )
    idx1.close()

    idx2 = HybridIndex(db_path=db_file)
    try:
        st = idx2.stats()
        assert st["documents"] == 1
        assert st["chunks"] >= 1
        assert st["fts5_ready"] is True
        res = idx2.search("standby replica WAL lag 500 MB", top_k=3)
        assert len(res) >= 1
        assert res[0].chunk.doc_id == "custom_doc"
    finally:
        idx2.close()


def test_reingest_same_doc_id_replaces_old_chunks(tmp_path: Path) -> None:
    idx = HybridIndex(db_path=tmp_path / "reingest.sqlite")
    try:
        idx.ingest_document("doc_a", "# Alpha\n\nOld token zeta999.\n")
        assert len(idx.search_lexical("zeta999")) == 1

        idx.ingest_document("doc_a", "# Alpha\n\nNew token omega777.\n")
        assert len(idx.search_lexical("zeta999")) == 0
        assert len(idx.search_lexical("omega777")) == 1
        assert idx.stats()["documents"] == 1
    finally:
        idx.close()
