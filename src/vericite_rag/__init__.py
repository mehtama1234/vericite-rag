"""VeriCite RAG: Hybrid retrieval, span provenance, claim verification, and CI eval gate."""

from vericite_rag.chunker import HeadingChunker, compute_sha256
from vericite_rag.index import HybridIndex
from vericite_rag.models import (
    Chunk,
    ClaimVerification,
    EvalCaseResult,
    EvalReport,
    EvalThresholds,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    SpanProvenance,
)
from vericite_rag.verifier import CitationVerifier

__all__ = [
    "Chunk",
    "CitationVerifier",
    "ClaimVerification",
    "EvalCaseResult",
    "EvalReport",
    "EvalThresholds",
    "HeadingChunker",
    "HealthResponse",
    "HybridIndex",
    "IngestRequest",
    "IngestResponse",
    "QueryRequest",
    "QueryResponse",
    "RetrievedChunk",
    "SpanProvenance",
    "compute_sha256",
]

__version__ = "0.1.0"
