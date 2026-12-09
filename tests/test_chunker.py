"""Tests for HeadingChunker exact character-offset provenance and SHA-256 verification."""

from pathlib import Path

import pytest

from vericite_rag.chunker import HeadingChunker, compute_sha256

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


def test_chunker_exact_offsets_and_sha256_on_all_corpus_docs() -> None:
    chunker = HeadingChunker(max_chars=700, overlap_chars=100)
    md_files = sorted(CORPUS_DIR.glob("*.md"))
    assert len(md_files) >= 10

    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        chunks = chunker.chunk_document(doc_id=path.stem, content=raw)
        assert len(chunks) >= 1
        for chunk in chunks:
            # Strict byte-accurate span provenance invariant
            assert raw[chunk.start_char : chunk.end_char] == chunk.text
            assert chunk.sha256 == compute_sha256(chunk.text)
            assert chunk.doc_id == path.stem
            assert chunk.section


def test_chunker_tracks_nested_heading_breadcrumbs() -> None:
    doc = (
        "# Root Spec\n\n"
        "Intro paragraph explaining the specification purpose and scope.\n\n"
        "## Core Functions\n\n"
        "Overview of core functions.\n\n"
        "### Measure\n\n"
        "Quantitative red-teaming and subgroup benchmarking details.\n\n"
        "## Appendix\n\n"
        "Closing appendix notes.\n"
    )
    chunker = HeadingChunker(max_chars=500, overlap_chars=60)
    chunks = chunker.chunk_document(doc_id="spec", content=doc)
    sections = [c.section for c in chunks]
    assert "Root Spec > Core Functions > Measure" in sections
    assert "Root Spec > Appendix" in sections
    for c in chunks:
        assert doc[c.start_char : c.end_char] == c.text


def test_chunker_sliding_window_overlap_on_long_section() -> None:
    para = " ".join(f"Sentence number {i} explains paged KV cache block allocation." for i in range(40))
    doc = f"# Long Section\n\n## Details\n\n{para}\n"
    chunker = HeadingChunker(max_chars=400, overlap_chars=80)
    chunks = chunker.chunk_document(doc_id="long", content=doc)
    assert len(chunks) >= 4
    # Verify adjacent windows overlap in character coordinates and stay exact
    for prev, curr in zip(chunks, chunks[1:]):
        assert curr.start_char < prev.end_char
        assert doc[curr.start_char : curr.end_char] == curr.text


def test_chunker_rejects_invalid_window_params() -> None:
    with pytest.raises(ValueError):
        HeadingChunker(max_chars=50, overlap_chars=10)
    with pytest.raises(ValueError):
        HeadingChunker(max_chars=300, overlap_chars=300)
