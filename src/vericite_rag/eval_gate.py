"""Locked holdout evaluation suite and CI regression gate for VeriCite RAG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from vericite_rag.index import HybridIndex
from vericite_rag.models import EvalCaseResult, EvalReport, EvalThresholds
from vericite_rag.verifier import CitationVerifier


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: Literal["lexical", "semantic", "multi_hop", "unanswerable"]
    query: str
    expected_docs: tuple[str, ...]
    expected_abstain: bool = False


EVAL_SUITE: tuple[EvalCase, ...] = (
    # Lexical (6 cases)
    EvalCase(
        case_id="lex-01",
        category="lexical",
        query="What HTTP status code does If-Match return when an ETag precondition fails in RFC 9110?",
        expected_docs=("rfc9110_http_semantics",),
    ),
    EvalCase(
        case_id="lex-02",
        category="lexical",
        query="What is the sign convention of SQLite FTS5 bm25() scores?",
        expected_docs=("sqlite_fts5_bm25_internals",),
    ),
    EvalCase(
        case_id="lex-03",
        category="lexical",
        query="How is the code_challenge derived using S256 in RFC 7636 PKCE?",
        expected_docs=("oauth2_pkce_rfc7636",),
    ),
    EvalCase(
        case_id="lex-04",
        category="lexical",
        query="What ports does OTLP use for gRPC and HTTP in OpenTelemetry?",
        expected_docs=("opentelemetry_observability_spec",),
    ),
    EvalCase(
        case_id="lex-05",
        category="lexical",
        query="What exit code does the Linux OOMKiller produce when a Kubernetes container exceeds memory limits?",
        expected_docs=("kubernetes_pod_scheduling_probes",),
    ),
    EvalCase(
        case_id="lex-06",
        category="lexical",
        query="What is the default autovacuum_freeze_max_age in PostgreSQL to prevent XID wraparound?",
        expected_docs=("postgres_mvcc_wal_internals",),
    ),
    # Semantic / Paraphrase (6 cases)
    EvalCase(
        case_id="sem-01",
        category="semantic",
        query="How does vLLM eliminate GPU memory waste from reserving maximum sequence lengths?",
        expected_docs=("vllm_pagedattention_architecture",),
    ),
    EvalCase(
        case_id="sem-02",
        category="semantic",
        query="How can an LLM agent be prevented from running dangerous irreversible tool actions?",
        expected_docs=("owasp_llm_top10_2025",),
    ),
    EvalCase(
        case_id="sem-03",
        category="semantic",
        query="Which NIST AI RMF lifecycle stage focuses on red-teaming, subgroup tests, and quantitative risk benchmarking?",
        expected_docs=("nist_ai_rmf_1_0",),
    ),
    EvalCase(
        case_id="sem-04",
        category="semantic",
        query="Why does FlashAttention avoid writing the quadratic attention matrix to slow off-chip GPU memory?",
        expected_docs=("transformer_flashattention_memory",),
    ),
    EvalCase(
        case_id="sem-05",
        category="semantic",
        query="Why must TLS 1.3 servers restrict 0-RTT early data to side-effect-free requests?",
        expected_docs=("tls13_rfc8446_handshake",),
    ),
    EvalCase(
        case_id="sem-06",
        category="semantic",
        query="How does Reciprocal Rank Fusion combine incompatible lexical and vector relevance scores?",
        expected_docs=("rag_evaluation_metrics_provenance",),
    ),
    # Multi-hop (6 cases)
    EvalCase(
        case_id="mh-01",
        category="multi_hop",
        query="How do OWASP LLM09 misinformation mitigations relate to claim-to-span verification and calibrated abstention?",
        expected_docs=("owasp_llm_top10_2025", "rag_evaluation_metrics_provenance"),
    ),
    EvalCase(
        case_id="mh-02",
        category="multi_hop",
        query="Compare how HTTP safe idempotent methods in RFC 9110 relate to TLS 1.3 0-RTT replay safety requirements.",
        expected_docs=("rfc9110_http_semantics", "tls13_rfc8446_handshake"),
    ),
    EvalCase(
        case_id="mh-03",
        category="multi_hop",
        query="How do vLLM PagedAttention KV-cache paging and FlashAttention GQA jointly address transformer inference memory bottlenecks?",
        expected_docs=("vllm_pagedattention_architecture", "transformer_flashattention_memory"),
    ),
    EvalCase(
        case_id="mh-04",
        category="multi_hop",
        query="How do SQLite FTS5 BM25 negative scores and Reciprocal Rank Fusion k=60 work together in hybrid RAG?",
        expected_docs=("sqlite_fts5_bm25_internals", "rag_evaluation_metrics_provenance"),
    ),
    EvalCase(
        case_id="mh-05",
        category="multi_hop",
        query="How do OWASP LLM04 data poisoning defenses and NIST AI RMF Measure and Manage functions protect production AI systems?",
        expected_docs=("owasp_llm_top10_2025", "nist_ai_rmf_1_0"),
    ),
    EvalCase(
        case_id="mh-06",
        category="multi_hop",
        query="How do OpenTelemetry traceparent headers and Kubernetes readiness probes help diagnose and isolate unhealthy microservices?",
        expected_docs=("opentelemetry_observability_spec", "kubernetes_pod_scheduling_probes"),
    ),
    # Unanswerable / Abstention (6 cases)
    EvalCase(
        case_id="abs-01",
        category="unanswerable",
        query="What is the Basel III minimum Common Equity Tier 1 capital ratio for global systemically important banks?",
        expected_docs=(),
        expected_abstain=True,
    ),
    EvalCase(
        case_id="abs-02",
        category="unanswerable",
        query="How does CRISPR-Cas9 recognize the NGG protospacer adjacent motif during DNA cleavage?",
        expected_docs=(),
        expected_abstain=True,
    ),
    EvalCase(
        case_id="abs-03",
        category="unanswerable",
        query="What hydration percentage and proofing temperature are recommended for San Francisco sourdough bread?",
        expected_docs=(),
        expected_abstain=True,
    ),
    EvalCase(
        case_id="abs-04",
        category="unanswerable",
        query="What is the wingspan and MTOW specification of the Boeing 787-9 Dreamliner aircraft?",
        expected_docs=(),
        expected_abstain=True,
    ),
    EvalCase(
        case_id="abs-05",
        category="unanswerable",
        query="Under IFRS 16 lease accounting, how is the right-of-use asset amortized over the lease term?",
        expected_docs=(),
        expected_abstain=True,
    ),
    EvalCase(
        case_id="abs-06",
        category="unanswerable",
        query="What lattice spacing is used in quantum chromodynamics simulations of pion decay constants?",
        expected_docs=(),
        expected_abstain=True,
    ),
)


def _dedupe_docs(doc_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    return ordered


def _compute_ndcg_at_k(ranked_docs: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 1.0
    dcg = 0.0
    for rank_idx, doc_id in enumerate(ranked_docs[:k], start=1):
        rel = 1.0 if doc_id in relevant else 0.0
        if rel > 0:
            dcg += rel / math.log2(rank_idx + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def run_eval_gate(
    index: HybridIndex,
    thresholds: EvalThresholds | None = None,
    top_k: int = 5,
    abstention_threshold: float = 0.32,
    mode: str = "local",
    suite: tuple[EvalCase, ...] = EVAL_SUITE,
) -> EvalReport:
    """Execute the locked holdout benchmark and check regression thresholds."""
    gate_thresholds = thresholds or EvalThresholds()
    verifier = CitationVerifier(index)

    case_results: list[EvalCaseResult] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    cit_precs: list[float] = []

    answerable_total = 0
    unanswerable_total = 0
    unanswerable_abstained = 0
    false_abstentions = 0
    abstention_correct_count = 0

    cat_buckets: dict[str, list[EvalCaseResult]] = {}

    for case in suite:
        resp = verifier.answer_and_verify(
            query=case.query,
            top_k=top_k,
            abstention_threshold=abstention_threshold,
            mode=mode,
        )
        ranked_docs = _dedupe_docs([rc.chunk.doc_id for rc in resp.retrieved])
        abstention_ok = resp.abstained == case.expected_abstain
        if abstention_ok:
            abstention_correct_count += 1

        if case.expected_abstain:
            unanswerable_total += 1
            if resp.abstained:
                unanswerable_abstained += 1
            res = EvalCaseResult(
                case_id=case.case_id,
                category=case.category,
                query=case.query,
                expected_docs=[],
                retrieved_docs=ranked_docs[:top_k],
                recall_at_k=None,
                reciprocal_rank=None,
                ndcg_at_5=None,
                citation_precision=None,
                expected_abstain=True,
                actual_abstain=resp.abstained,
                abstention_correct=abstention_ok,
                confidence=resp.confidence,
                passed=abstention_ok,
            )
        else:
            answerable_total += 1
            if resp.abstained:
                false_abstentions += 1
            rel_set = set(case.expected_docs)
            top_docs = ranked_docs[:top_k]
            hits = len(rel_set & set(top_docs))
            recall = hits / len(rel_set)

            rr = 0.0
            for idx, doc_id in enumerate(top_docs, start=1):
                if doc_id in rel_set:
                    rr = 1.0 / idx
                    break

            ndcg = _compute_ndcg_at_k(ranked_docs, rel_set, k=5)

            # Citation precision: fraction of claims supported AND pointing to expected relevant docs
            if resp.abstained or not resp.claims:
                cit_prec = 0.0
            else:
                valid_claims = sum(
                    1
                    for c in resp.claims
                    if c.supported and c.provenance is not None and c.provenance.doc_id in rel_set
                )
                cit_prec = valid_claims / len(resp.claims)

            recalls.append(recall)
            mrrs.append(rr)
            ndcgs.append(ndcg)
            cit_precs.append(cit_prec)

            case_passed = recall > 0 and abstention_ok and cit_prec >= 0.5
            res = EvalCaseResult(
                case_id=case.case_id,
                category=case.category,
                query=case.query,
                expected_docs=list(case.expected_docs),
                retrieved_docs=top_docs,
                recall_at_k=round(recall, 4),
                reciprocal_rank=round(rr, 4),
                ndcg_at_5=round(ndcg, 4),
                citation_precision=round(cit_prec, 4),
                expected_abstain=False,
                actual_abstain=resp.abstained,
                abstention_correct=abstention_ok,
                confidence=resp.confidence,
                passed=case_passed,
            )

        case_results.append(res)
        cat_buckets.setdefault(case.category, []).append(res)

    mean_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
    mean_mrr = round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0
    mean_ndcg = round(sum(ndcgs) / len(ndcgs), 4) if ndcgs else 0.0
    mean_cit_prec = round(sum(cit_precs) / len(cit_precs), 4) if cit_precs else 0.0
    abstention_acc = round(abstention_correct_count / len(suite), 4) if suite else 0.0
    unans_rate = round(unanswerable_abstained / unanswerable_total, 4) if unanswerable_total else 1.0
    false_abs_rate = round(false_abstentions / answerable_total, 4) if answerable_total else 0.0

    failures: list[str] = []
    if mean_recall < gate_thresholds.min_recall_at_k:
        failures.append(
            f"Recall@{top_k} {mean_recall:.4f} < min {gate_thresholds.min_recall_at_k:.4f}"
        )
    if mean_mrr < gate_thresholds.min_mrr:
        failures.append(f"MRR {mean_mrr:.4f} < min {gate_thresholds.min_mrr:.4f}")
    if mean_ndcg < gate_thresholds.min_ndcg_at_5:
        failures.append(f"nDCG@5 {mean_ndcg:.4f} < min {gate_thresholds.min_ndcg_at_5:.4f}")
    if mean_cit_prec < gate_thresholds.min_citation_precision:
        failures.append(
            f"Citation Precision {mean_cit_prec:.4f} < min {gate_thresholds.min_citation_precision:.4f}"
        )
    if abstention_acc < gate_thresholds.min_abstention_accuracy:
        failures.append(
            f"Abstention Accuracy {abstention_acc:.4f} < min {gate_thresholds.min_abstention_accuracy:.4f}"
        )

    breakdown: dict[str, dict[str, float]] = {}
    for cat, items in cat_buckets.items():
        if cat == "unanswerable":
            breakdown[cat] = {
                "cases": float(len(items)),
                "abstention_accuracy": round(
                    sum(1.0 for x in items if x.abstention_correct) / len(items), 4
                ),
            }
        else:
            breakdown[cat] = {
                "cases": float(len(items)),
                "recall_at_k": round(
                    sum(x.recall_at_k or 0.0 for x in items) / len(items), 4
                ),
                "mrr": round(
                    sum(x.reciprocal_rank or 0.0 for x in items) / len(items), 4
                ),
                "ndcg_at_5": round(
                    sum(x.ndcg_at_5 or 0.0 for x in items) / len(items), 4
                ),
                "citation_precision": round(
                    sum(x.citation_precision or 0.0 for x in items) / len(items), 4
                ),
            }

    return EvalReport(
        mode=mode,
        total_cases=len(suite),
        answerable_cases=answerable_total,
        unanswerable_cases=unanswerable_total,
        recall_at_k=mean_recall,
        mrr=mean_mrr,
        ndcg_at_5=mean_ndcg,
        citation_precision=mean_cit_prec,
        abstention_accuracy=abstention_acc,
        unanswerable_abstention_rate=unans_rate,
        false_abstention_rate=false_abs_rate,
        thresholds=gate_thresholds,
        passed=len(failures) == 0,
        failures=failures,
        category_breakdown=breakdown,
        cases=case_results,
    )
