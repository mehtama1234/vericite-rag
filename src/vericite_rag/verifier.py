"""Sentence-level claim-to-span citation verifier and calibrated abstention engine."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx
import numpy as np

from vericite_rag.chunker import compute_sha256
from vericite_rag.embeddings import simple_stem, tokenize
from vericite_rag.index import HybridIndex
from vericite_rag.models import (
    ClaimVerification,
    QueryResponse,
    RetrievedChunk,
    SpanProvenance,
)

ABSTAINED_TEXT = "ABSTAINED: insufficient grounded evidence"

_CITATION_TAG_RE = re.compile(r"\s*\[\d+\]\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])")
_MARKDOWN_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+.*$")
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")
_NUM_CODE_RE = re.compile(r"\b(?:[a-z]*\d+[a-z0-9._-]*|\d+(?:\.\d+)?%?)\b", re.IGNORECASE)


def extract_claims(text: str) -> list[str]:
    """Split an answer into atomic declarative claims, stripping inline citation markers."""
    cleaned = _CITATION_TAG_RE.sub(" ", text).strip()
    if not cleaned:
        return []
    raw_parts: list[str] = []
    for block in cleaned.splitlines():
        block = block.strip()
        if not block or _MARKDOWN_HEADING_LINE_RE.match(block):
            continue
        block = _BULLET_PREFIX_RE.sub("", block)
        raw_parts.extend(_SENTENCE_SPLIT_RE.split(block))

    claims = [p.strip() for p in raw_parts if len(p.strip()) >= 12]
    if not claims and cleaned:
        claims = [cleaned]
    return claims


def _split_chunk_sentences(chunk_text: str) -> list[tuple[str, int, int]]:
    """Return (sentence_text, rel_start, rel_end) spans inside a chunk, skipping heading lines."""
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for line in chunk_text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and not _MARKDOWN_HEADING_LINE_RE.match(stripped):
            line_offset = line.find(stripped)
            base = cursor + max(0, line_offset)
            # Split long lines into individual sentences while preserving exact relative offsets
            pos = 0
            for m in _SENTENCE_SPLIT_RE.finditer(stripped):
                seg = stripped[pos : m.start()].strip()
                if len(seg) >= 20:
                    seg_rel = stripped.find(seg, pos)
                    spans.append((seg, base + seg_rel, base + seg_rel + len(seg)))
                pos = m.end()
            tail = stripped[pos:].strip()
            if len(tail) >= 20:
                seg_rel = stripped.find(tail, pos)
                spans.append((tail, base + seg_rel, base + seg_rel + len(tail)))
        cursor += len(line)
    return spans


class CitationVerifier:
    """Aligns answer claims to exact source character spans and enforces calibrated abstention."""

    def __init__(self, index: HybridIndex, okf_adapter: Any | None = None) -> None:
        self.index = index
        self.okf_adapter = okf_adapter

    def _resolve_cited_okf_sha256(self, verifications: list[ClaimVerification]) -> str | None:
        """Resolve document-level OKF SHA-256 from OKFCorpusAdapter.manifest / documents.sha256."""
        seen: set[str] = set()
        cited_doc_ids: list[str] = []
        for v in verifications:
            if v.supported and v.provenance is not None and v.provenance.doc_id not in seen:
                seen.add(v.provenance.doc_id)
                cited_doc_ids.append(v.provenance.doc_id)

        for doc_id in cited_doc_ids:
            if self.okf_adapter is not None and doc_id in getattr(self.okf_adapter, "manifest", {}):
                return str(self.okf_adapter.manifest[doc_id].okf_sha256)

            row = self.index.conn.execute(
                "SELECT sha256, content FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if row is None:
                continue
            content = str(row["content"])
            header = content.replace("\r\n", "\n")[:2000]
            is_okf = doc_id.startswith("concept.") or (
                header.startswith("---\n")
                and "ossie_model:" in header
                and "attestation_sha256:" in header
            )
            if is_okf:
                return str(row["sha256"])

        return None

    def _cosine(self, a: str, b: str) -> float:
        va = self.index.embedder.embed_query(a)
        vb = self.index.embedder.embed_query(b)
        if va.shape != vb.shape or va.size == 0:
            return 0.0
        return float(max(0.0, min(1.0, float(np.dot(va, vb)))))

    def _lexical_support(self, claim: str, span_text: str) -> float:
        c_tokens = tokenize(claim, drop_stopwords=True)
        if not c_tokens:
            return 0.0
        c_stems = {simple_stem(t) for t in c_tokens}
        s_tokens = tokenize(span_text, drop_stopwords=True)
        s_stems = {simple_stem(t) for t in s_tokens}

        stem_recall = len(c_stems & s_stems) / max(1, len(c_stems))

        # Penalize numeric/code hallucinations if the claim introduces numbers absent from the span
        c_nums = set(_NUM_CODE_RE.findall(claim.lower()))
        s_nums = set(_NUM_CODE_RE.findall(span_text.lower()))
        num_penalty = 1.0
        if c_nums:
            matched_nums = len(c_nums & s_nums)
            if matched_nums == 0:
                num_penalty = 0.65

        return max(0.0, min(1.0, stem_recall * num_penalty))

    def verify_claim(
        self,
        claim: str,
        retrieved: list[RetrievedChunk],
        min_support: float = 0.32,
    ) -> ClaimVerification:
        """Align a single atomic claim to the best supporting span across retrieved chunks."""
        best_score = -1.0
        best_lex = 0.0
        best_sem = 0.0
        best_idx: int | None = None
        best_chunk_id: str | None = None
        best_prov: SpanProvenance | None = None
        best_excerpt = ""

        for idx, rc in enumerate(retrieved, start=1):
            chunk = rc.chunk
            chunk_lex = self._lexical_support(claim, chunk.text)
            chunk_sem = self._cosine(claim, chunk.text)
            chunk_score = 0.65 * chunk_lex + 0.35 * chunk_sem

            # Also test sentence-level sub-spans inside the chunk for tighter span provenance
            sent_spans = _split_chunk_sentences(chunk.text)
            local_best_score = chunk_score
            local_best_lex = chunk_lex
            local_best_sem = chunk_sem
            local_start = chunk.start_char
            local_end = chunk.end_char
            local_text = chunk.text

            for sent_text, rel_s, rel_e in sent_spans:
                s_lex = self._lexical_support(claim, sent_text)
                s_sem = self._cosine(claim, sent_text)
                s_score = 0.65 * s_lex + 0.35 * s_sem
                if s_score >= local_best_score - 0.02:
                    local_best_score = max(local_best_score, s_score)
                    local_best_lex = s_lex
                    local_best_sem = s_sem
                    local_start = chunk.start_char + rel_s
                    local_end = chunk.start_char + rel_e
                    local_text = sent_text

            if local_best_score > best_score:
                best_score = local_best_score
                best_lex = local_best_lex
                best_sem = local_best_sem
                best_idx = idx
                best_chunk_id = chunk.chunk_id
                best_excerpt = local_text[:280]
                best_prov = SpanProvenance(
                    doc_id=chunk.doc_id,
                    section=chunk.section,
                    start_char=local_start,
                    end_char=local_end,
                    sha256=compute_sha256(local_text),
                )

        clamped = max(0.0, min(1.0, best_score if best_score > 0 else 0.0))
        supported = clamped >= min_support and best_prov is not None
        return ClaimVerification(
            claim=claim,
            supported=supported,
            support_score=round(clamped, 4),
            citation_index=best_idx if supported else None,
            chunk_id=best_chunk_id if supported else None,
            provenance=best_prov if supported else None,
            evidence_excerpt=best_excerpt if supported else "",
            lexical_overlap=round(best_lex, 4),
            semantic_score=round(best_sem, 4),
        )

    def _retrieval_grounding_confidence(
        self, query: str, retrieved: list[RetrievedChunk]
    ) -> tuple[float, str | None]:
        """Calibrate whether the retrieved evidence is sufficient to answer the query."""
        if not retrieved:
            return 0.0, "no candidate chunks retrieved"

        q_tokens = tokenize(query, drop_stopwords=True)
        q_stems = {simple_stem(t) for t in q_tokens}
        top3 = retrieved[:3]

        # Union coverage of query terms across top 3 chunks (handles multi-hop queries cleanly)
        union_stems: set[str] = set()
        for rc in top3:
            union_stems.update(
                simple_stem(t)
                for t in tokenize(f"{rc.chunk.title} {rc.chunk.section} {rc.chunk.text}", drop_stopwords=True)
            )
        union_coverage = len(q_stems & union_stems) / max(1, len(q_stems))

        top_dense = max(rc.dense_score for rc in top3)
        top_bm25 = max(rc.bm25_score for rc in top3)
        top1_cov = retrieved[0].query_coverage
        bm25_strength = min(1.0, top_bm25 / 12.0)

        # Calibrated grounding confidence combining query-term coverage, absolute BM25 strength, and dense similarity
        confidence = max(
            0.0,
            min(
                1.0,
                0.40 * union_coverage
                + 0.25 * top1_cov
                + 0.20 * bm25_strength
                + 0.15 * max(0.0, top_dense),
            ),
        )

        # Explicit low-evidence guardrails for out-of-corpus queries
        if union_coverage < 0.30 and top1_cov < 0.20:
            return round(confidence, 4), (
                f"insufficient query-term grounding in corpus "
                f"(union_coverage={union_coverage:.2f}, top1_coverage={top1_cov:.2f})"
            )
        if top_bm25 == 0.0 and top_dense < 0.35:
            return round(confidence, 4), (
                f"no lexical match and weak semantic similarity (dense={top_dense:.2f})"
            )
        return round(confidence, 4), None

    def _synthesize_local_answer(
        self, query: str, retrieved: list[RetrievedChunk], max_sentences: int = 3
    ) -> str:
        """Select complementary, high-relevance evidence sentences across top retrieved chunks."""
        q_tokens = tokenize(query, drop_stopwords=True)
        q_stems = {simple_stem(t) for t in q_tokens}

        candidates: list[tuple[float, int, str, set[str]]] = []
        for idx, rc in enumerate(retrieved[:4], start=1):
            for sent, _, _ in _split_chunk_sentences(rc.chunk.text):
                clean_sent = _BULLET_PREFIX_RE.sub("", sent).strip()
                if len(clean_sent) < 24:
                    continue
                s_stems = {simple_stem(t) for t in tokenize(clean_sent, drop_stopwords=True)}
                overlap = len(q_stems & s_stems) / max(1, len(q_stems))
                sem = self._cosine(query, clean_sent)
                score = 0.50 * overlap + 0.30 * sem + 0.20 * rc.rerank_score
                candidates.append((score, idx, clean_sent, s_stems))

        if not candidates:
            top_chunk = retrieved[0].chunk
            snippet = top_chunk.text.strip().splitlines()[-1][:240]
            return f"{snippet} [1]"

        candidates.sort(key=lambda item: -item[0])

        # Greedily select sentences that cover new query terms (supports multi-hop synthesis)
        selected: list[tuple[int, str]] = []
        covered_stems: set[str] = set()
        used_texts: set[str] = set()
        used_chunk_indices: set[int] = set()

        while len(selected) < max_sentences and candidates:
            best_pos = -1
            best_gain = -1.0
            for i, (base_score, idx, text, s_stems) in enumerate(candidates):
                if text in used_texts:
                    continue
                new_q_terms = len((q_stems - covered_stems) & s_stems) / max(1, len(q_stems))
                diversity_bonus = 0.08 if idx not in used_chunk_indices else 0.0
                gain = base_score + 0.45 * new_q_terms + diversity_bonus
                if gain > best_gain:
                    best_gain = gain
                    best_pos = i

            if best_pos == -1:
                break
            base_score, idx, text, s_stems = candidates.pop(best_pos)
            # Stop adding weak trailing sentences if we already have at least 1 strong sentence
            if selected and base_score < 0.26 and len((q_stems - covered_stems) & s_stems) == 0:
                break
            used_texts.add(text)
            used_chunk_indices.add(idx)
            covered_stems.update(s_stems)
            # Ensure sentence ends cleanly with punctuation before citation tag
            if text[-1] not in ".!?":
                text = text + "."
            selected.append((idx, text))

        return " ".join(f"{sent} [{idx}]" for idx, sent in selected)

    def _synthesize_live_api_answer(self, query: str, retrieved: list[RetrievedChunk]) -> str:
        """Optional OpenAI Chat Completions synthesis when --mode live-api is explicitly requested."""
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is required when mode='live-api'"
            )
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        context_blocks = []
        for idx, rc in enumerate(retrieved[:5], start=1):
            context_blocks.append(
                f"[{idx}] ({rc.chunk.doc_id} | {rc.chunk.section})\n{rc.chunk.text}"
            )
        context = "\n\n".join(context_blocks)
        system_prompt = (
            "You are a grounded technical assistant. Answer ONLY using facts explicitly stated in "
            "the provided sources. Cite every sentence with [n] matching the source index. "
            f"If the sources do not contain enough evidence to answer the question, reply with "
            f"exactly: {ABSTAINED_TEXT}"
        )
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": f"Sources:\n{context}\n\nQuestion: {query}",
                    },
                ],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()

    def answer_and_verify(
        self,
        query: str,
        top_k: int = 5,
        abstention_threshold: float = 0.32,
        mode: str = "local",
    ) -> QueryResponse:
        """Full RAG pipeline: hybrid search -> grounding calibration -> synthesis -> claim verification."""
        t0 = time.perf_counter()
        retrieved = self.index.search(query, top_k=top_k)
        retrieval_conf, guardrail_reason = self._retrieval_grounding_confidence(query, retrieved)

        if guardrail_reason is not None or retrieval_conf < abstention_threshold:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return QueryResponse(
                query=query,
                answer=ABSTAINED_TEXT,
                abstained=True,
                abstention_reason=guardrail_reason
                or f"retrieval confidence {retrieval_conf:.2f} < threshold {abstention_threshold:.2f}",
                confidence=retrieval_conf,
                citation_precision=1.0,
                claims=[],
                retrieved=retrieved,
                latency_ms=latency_ms,
                mode=mode,
            )

        if mode == "live-api":
            draft_answer = self._synthesize_live_api_answer(query, retrieved)
            if draft_answer.startswith("ABSTAINED"):
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return QueryResponse(
                    query=query,
                    answer=ABSTAINED_TEXT,
                    abstained=True,
                    abstention_reason="live-api model abstained due to insufficient evidence",
                    confidence=retrieval_conf,
                    citation_precision=1.0,
                    claims=[],
                    retrieved=retrieved,
                    latency_ms=latency_ms,
                    mode=mode,
                )
        else:
            draft_answer = self._synthesize_local_answer(query, retrieved)

        claims = extract_claims(draft_answer)
        verifications = [
            self.verify_claim(c, retrieved, min_support=abstention_threshold) for c in claims
        ]

        supported_count = sum(1 for v in verifications if v.supported)
        citation_precision = (
            supported_count / len(verifications) if verifications else 0.0
        )
        mean_support = (
            sum(v.support_score for v in verifications) / len(verifications)
            if verifications
            else 0.0
        )
        overall_conf = round(0.55 * retrieval_conf + 0.45 * mean_support, 4)

        if supported_count == 0 or citation_precision < 0.5:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return QueryResponse(
                query=query,
                answer=ABSTAINED_TEXT,
                abstained=True,
                abstention_reason=(
                    f"claim verification failed ({supported_count}/{len(verifications)} claims supported)"
                ),
                confidence=overall_conf,
                citation_precision=round(citation_precision, 4),
                claims=verifications,
                retrieved=retrieved,
                latency_ms=latency_ms,
                mode=mode,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        okf_sha256 = self._resolve_cited_okf_sha256(verifications)
        return QueryResponse(
            query=query,
            answer=draft_answer,
            abstained=False,
            abstention_reason=None,
            confidence=overall_conf,
            citation_precision=round(citation_precision, 4),
            claims=verifications,
            retrieved=retrieved,
            latency_ms=latency_ms,
            mode=mode,
            okf_sha256=okf_sha256,
        )
