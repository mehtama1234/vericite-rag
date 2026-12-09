"""FastAPI TestClient and CLI end-to-end integration tests."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vericite_rag.api import create_app
from vericite_rag.cli import main as cli_main
from vericite_rag.verifier import ABSTAINED_TEXT

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app(db_path=":memory:", corpus_dir=CORPUS_DIR)
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 10
    assert body["chunks"] >= 25
    assert body["fts5_ready"] is True


def test_root_serves_signal_desk_ui(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "VeriCite RAG" in resp.text
    # Zero external CDN dependencies
    assert "cdn.jsdelivr.net" not in resp.text
    assert "unpkg.com" not in resp.text


def test_query_endpoint_grounded_and_abstained(client: TestClient) -> None:
    r_ok = client.post(
        "/v1/query",
        json={"query": "What ports does OTLP use for gRPC and HTTP in OpenTelemetry?", "top_k": 5},
    )
    assert r_ok.status_code == 200
    body_ok = r_ok.json()
    assert body_ok["abstained"] is False
    assert len(body_ok["claims"]) >= 1
    assert body_ok["claims"][0]["provenance"]["doc_id"] == "opentelemetry_observability_spec"

    r_abs = client.post(
        "/v1/query",
        json={"query": "What is the wingspan and MTOW of a Boeing 787-9 Dreamliner?", "top_k": 5},
    )
    assert r_abs.status_code == 200
    body_abs = r_abs.json()
    assert body_abs["abstained"] is True
    assert body_abs["answer"] == ABSTAINED_TEXT


def test_ingest_endpoint_makes_new_document_immediately_searchable(client: TestClient) -> None:
    payload = {
        "doc_id": "runbook_canary_rollout",
        "content": (
            "# Canary Rollout Standard\n\n"
            "## Traffic Shifting\n\n"
            "Shift 5% of production traffic to the canary shard for 15 minutes and abort automatically "
            "if HTTP 5xx error rate exceeds 0.2%.\n"
        ),
    }
    r_ing = client.post("/v1/ingest", json=payload)
    assert r_ing.status_code == 200
    ing_body = r_ing.json()
    assert ing_body["doc_id"] == "runbook_canary_rollout"
    assert ing_body["chunks_indexed"] >= 1

    r_q = client.post(
        "/v1/query",
        json={"query": "What HTTP 5xx threshold triggers automatic canary rollout abort?"},
    )
    assert r_q.status_code == 200
    q_body = r_q.json()
    assert q_body["abstained"] is False
    assert q_body["retrieved"][0]["chunk"]["doc_id"] == "runbook_canary_rollout"


def test_eval_endpoint_returns_passing_gate_report(client: TestClient) -> None:
    resp = client.get("/v1/eval")
    assert resp.status_code == 200
    report = resp.json()
    assert report["passed"] is True
    assert report["total_cases"] >= 20
    assert report["recall_at_k"] >= 0.85


def test_cli_index_query_and_eval_gate(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_test.sqlite"
    rc_idx = cli_main(["index", "--corpus", str(CORPUS_DIR), "--db", str(db_path)])
    assert rc_idx == 0
    assert db_path.exists()

    rc_q = cli_main(["query", "What is SQLite FTS5 bm25 sign convention?", "--db", str(db_path), "--json"])
    assert rc_q == 0

    rc_eval = cli_main(["eval-gate", "--corpus", str(CORPUS_DIR), "--db", str(db_path)])
    assert rc_eval == 0

    rc_fail = cli_main(
        ["eval-gate", "--corpus", str(CORPUS_DIR), "--db", str(db_path), "--min-mrr", "1.05"]
    )
    assert rc_fail == 1
