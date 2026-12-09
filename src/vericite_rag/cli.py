"""Command-line interface for VeriCite RAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from vericite_rag.api import create_app
from vericite_rag.eval_gate import run_eval_gate
from vericite_rag.index import HybridIndex
from vericite_rag.models import EvalThresholds
from vericite_rag.verifier import CitationVerifier


def _cmd_index(args: argparse.Namespace) -> int:
    corpus_path = Path(args.corpus)
    if not corpus_path.is_dir():
        print(f"Error: corpus directory not found: {corpus_path}", file=sys.stderr)
        return 2
    idx = HybridIndex(db_path=args.db, embedder_provider=args.embedder)
    try:
        summary = idx.ingest_directory(corpus_path)
        print(
            f"Indexed {summary['documents']} documents ({summary['chunks']} chunks) "
            f"into {args.db} using {idx.embedder.name}"
        )
    finally:
        idx.close()
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    idx = HybridIndex(db_path=args.db, embedder_provider=args.embedder)
    try:
        if idx.stats()["chunks"] == 0 and args.corpus:
            idx.ingest_directory(args.corpus)
        verifier = CitationVerifier(idx)
        resp = verifier.answer_and_verify(
            query=args.query,
            top_k=args.top_k,
            abstention_threshold=args.abstention_threshold,
            mode=args.mode,
        )
        if args.json:
            print(resp.model_dump_json(indent=2))
        else:
            status = "ABSTAINED" if resp.abstained else "GROUNDED"
            print(f"[{status}] confidence={resp.confidence:.3f} citation_precision={resp.citation_precision:.3f} ({resp.latency_ms:.1f}ms)")
            print(f"\nAnswer:\n{resp.answer}\n")
            if resp.claims:
                print("Verified Claims:")
                for i, c in enumerate(resp.claims, start=1):
                    mark = "OK" if c.supported else "UNSUPPORTED"
                    prov = (
                        f"{c.provenance.doc_id} | {c.provenance.section} | "
                        f"[{c.provenance.start_char}:{c.provenance.end_char}] | "
                        f"sha256:{c.provenance.sha256[:12]}"
                        if c.provenance
                        else "none"
                    )
                    print(f"  {i}. [{mark} {c.support_score:.3f}] {c.claim}")
                    print(f"     span: {prov}")
    finally:
        idx.close()
    return 0


def _cmd_eval_gate(args: argparse.Namespace) -> int:
    idx = HybridIndex(db_path=args.db, embedder_provider=args.embedder)
    try:
        if args.rebuild or idx.stats()["chunks"] == 0:
            corpus_path = Path(args.corpus)
            if not corpus_path.is_dir():
                print(f"Error: corpus directory not found: {corpus_path}", file=sys.stderr)
                return 2
            idx.ingest_directory(corpus_path)

        thresholds = EvalThresholds(
            min_recall_at_k=args.min_recall,
            min_mrr=args.min_mrr,
            min_ndcg_at_5=args.min_ndcg,
            min_citation_precision=args.min_citation_precision,
            min_abstention_accuracy=args.min_abstention_accuracy,
        )
        report = run_eval_gate(
            index=idx,
            thresholds=thresholds,
            top_k=args.top_k,
            abstention_threshold=args.abstention_threshold,
            mode=args.mode,
        )

        if args.json:
            print(report.model_dump_json(indent=2))
        else:
            verdict = "PASS" if report.passed else "FAIL"
            print(f"=== VeriCite RAG Eval Gate [{verdict}] (mode={report.mode}) ===")
            print(
                f"Cases: {report.total_cases} total "
                f"({report.answerable_cases} answerable, {report.unanswerable_cases} unanswerable)"
            )
            print(f"Recall@{args.top_k}:           {report.recall_at_k:.4f} (min {thresholds.min_recall_at_k:.4f})")
            print(f"MRR:                {report.mrr:.4f} (min {thresholds.min_mrr:.4f})")
            print(f"nDCG@5:             {report.ndcg_at_5:.4f} (min {thresholds.min_ndcg_at_5:.4f})")
            print(f"Citation Precision: {report.citation_precision:.4f} (min {thresholds.min_citation_precision:.4f})")
            print(f"Abstention Acc:     {report.abstention_accuracy:.4f} (min {thresholds.min_abstention_accuracy:.4f})")
            print(f"Unans Abstain Rate: {report.unanswerable_abstention_rate:.4f}")
            print(f"False Abstain Rate: {report.false_abstention_rate:.4f}")
            print("\nCategory Breakdown:")
            for cat, stats in report.category_breakdown.items():
                print(f"  - {cat}: {json.dumps(stats)}")
            if report.failures:
                print("\nGate Failures:")
                for f in report.failures:
                    print(f"  * {f}")
        return 0 if report.passed else 1
    finally:
        idx.close()


def _cmd_serve(args: argparse.Namespace) -> int:
    app = create_app(db_path=args.db, corpus_dir=args.corpus, embedder_provider=args.embedder)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vericite-rag",
        description="Hybrid RAG with SQLite FTS5, dense retrieval, span provenance, and CI eval gate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Chunk and index a corpus directory into SQLite.")
    p_idx.add_argument("--corpus", default="corpus", help="Path to markdown/text corpus directory.")
    p_idx.add_argument("--db", default="vericite.sqlite", help="SQLite index file path.")
    p_idx.add_argument("--embedder", choices=["local", "openai"], default="local")
    p_idx.set_defaults(func=_cmd_index)

    p_q = sub.add_parser("query", help="Run a grounded query with span-level citation verification.")
    p_q.add_argument("query", help="Natural-language technical query.")
    p_q.add_argument("--db", default="vericite.sqlite", help="SQLite index file path.")
    p_q.add_argument("--corpus", default="corpus", help="Fallback corpus dir if DB is empty.")
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--abstention-threshold", type=float, default=0.32)
    p_q.add_argument("--mode", choices=["local", "live-api"], default="local")
    p_q.add_argument("--embedder", choices=["local", "openai"], default="local")
    p_q.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_q.set_defaults(func=_cmd_query)

    p_ev = sub.add_parser("eval-gate", help="Run the locked holdout benchmark and exit non-zero on regression.")
    p_ev.add_argument("--corpus", default="corpus", help="Corpus directory to index/evaluate.")
    p_ev.add_argument("--db", default=":memory:", help="SQLite DB path (default: in-memory).")
    p_ev.add_argument("--rebuild", action="store_true", help="Force re-indexing the corpus.")
    p_ev.add_argument("--top-k", type=int, default=5)
    p_ev.add_argument("--abstention-threshold", type=float, default=0.32)
    p_ev.add_argument("--mode", choices=["local", "live-api"], default="local")
    p_ev.add_argument("--embedder", choices=["local", "openai"], default="local")
    p_ev.add_argument("--min-recall", type=float, default=0.85)
    p_ev.add_argument("--min-mrr", type=float, default=0.70)
    p_ev.add_argument("--min-ndcg", type=float, default=0.75)
    p_ev.add_argument("--min-citation-precision", type=float, default=0.85)
    p_ev.add_argument("--min-abstention-accuracy", type=float, default=0.85)
    p_ev.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_ev.set_defaults(func=_cmd_eval_gate)

    p_srv = sub.add_parser("serve", help="Start the FastAPI server and Signal-Desk workbench UI.")
    p_srv.add_argument("--corpus", default="corpus", help="Corpus directory if DB is empty.")
    p_srv.add_argument("--db", default="vericite.sqlite", help="SQLite index file path.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--embedder", choices=["local", "openai"], default="local")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
