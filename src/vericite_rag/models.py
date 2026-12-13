"""Pydantic v2 data models for VeriCite RAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SpanProvenance(BaseModel):
    """Exact byte/character provenance for a text span inside a source document."""

    doc_id: str
    section: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    sha256: str


class Chunk(BaseModel):
    """A single indexed chunk with exact character offsets and SHA-256 checksum."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    sha256: str
    text: str

    def provenance(self) -> SpanProvenance:
        return SpanProvenance(
            doc_id=self.doc_id,
            section=self.section,
            start_char=self.start_char,
            end_char=self.end_char,
            sha256=self.sha256,
        )


class RetrievedChunk(BaseModel):
    """A retrieved chunk annotated with lexical, dense, RRF, and rerank scores."""

    chunk: Chunk
    lexical_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    query_coverage: float = 0.0


class ClaimVerification(BaseModel):
    """Verification result aligning one atomic answer claim to a verified source span."""

    claim: str
    supported: bool
    support_score: float = Field(ge=0.0, le=1.0)
    citation_index: int | None = None
    chunk_id: str | None = None
    provenance: SpanProvenance | None = None
    evidence_excerpt: str = ""
    lexical_overlap: float = 0.0
    semantic_score: float = 0.0


class QueryRequest(BaseModel):
    """API request payload for grounded RAG querying."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    abstention_threshold: float = Field(default=0.32, ge=0.0, le=1.0)
    mode: Literal["local", "live-api"] = "local"


class QueryResponse(BaseModel):
    """API response payload containing grounded answer, provenance, and retrieval trace."""

    query: str
    answer: str
    abstained: bool
    abstention_reason: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    citation_precision: float = Field(ge=0.0, le=1.0)
    claims: list[ClaimVerification] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = 0.0
    mode: str = "local"
    okf_sha256: str | None = None


class IngestRequest(BaseModel):
    """API request payload for ingesting a markdown or plain-text document."""

    doc_id: str = Field(min_length=1, max_length=200)
    title: str | None = None
    content: str = Field(min_length=1)


class IngestResponse(BaseModel):
    """API response after indexing a document."""

    doc_id: str
    title: str
    chunks_indexed: int
    total_documents: int
    total_chunks: int
    doc_sha256: str


class HealthResponse(BaseModel):
    """Service health and index readiness summary."""

    status: Literal["ok"] = "ok"
    documents: int
    chunks: int
    fts5_ready: bool
    embedder: str
    db_path: str


class EvalThresholds(BaseModel):
    """Regression thresholds enforced by the CI evaluation gate."""

    min_recall_at_k: float = 0.85
    min_mrr: float = 0.70
    min_ndcg_at_5: float = 0.75
    min_citation_precision: float = 0.85
    min_abstention_accuracy: float = 0.85


class EvalCaseResult(BaseModel):
    """Per-query evaluation trace."""

    case_id: str
    category: Literal["lexical", "semantic", "multi_hop", "unanswerable"]
    query: str
    expected_docs: list[str]
    retrieved_docs: list[str]
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    ndcg_at_5: float | None = None
    citation_precision: float | None = None
    expected_abstain: bool
    actual_abstain: bool
    abstention_correct: bool
    confidence: float
    passed: bool


class EvalReport(BaseModel):
    """Aggregated evaluation gate report across the locked holdout suite."""

    mode: str
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    recall_at_k: float
    mrr: float
    ndcg_at_5: float
    citation_precision: float
    abstention_accuracy: float
    unanswerable_abstention_rate: float
    false_abstention_rate: float
    thresholds: EvalThresholds
    passed: bool
    failures: list[str] = Field(default_factory=list)
    category_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    cases: list[EvalCaseResult] = Field(default_factory=list)
