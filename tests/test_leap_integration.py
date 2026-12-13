"""M4 Leap 3 & Leap 5 black-box integration tests for VeriCite RAG."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from vericite_rag.api import _build_fallback_asgi_middleware, create_app
from vericite_rag.chunker import compute_sha256
from vericite_rag.index import HybridIndex
from vericite_rag.okf_adapter import (
    OKFCorpusAdapter,
    sync_okf_directory,
    verify_corpus_parity,
)
from vericite_rag.verifier import CitationVerifier


def _lf_sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def _write_okf_pair(
    repo_root: Path,
    *,
    rel_okf_path: str,
    concept_id: str,
    title: str,
    ossie_rel_path: str,
    ossie_yaml: str,
    body: str,
    attestation_override: str | None = None,
) -> tuple[Path, Path, str, str]:
    ossie_path = repo_root / ossie_rel_path
    ossie_path.parent.mkdir(parents=True, exist_ok=True)
    ossie_path.write_text(ossie_yaml.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    ossie_sha = _lf_sha256(ossie_yaml)

    attest_sha = attestation_override or ossie_sha
    okf_content = (
        "---\n"
        f"id: {concept_id}\n"
        f"title: {title}\n"
        "domain: finance\n"
        "owner: finance-controller@enterprise.local\n"
        f"ossie_model: {ossie_rel_path}\n"
        "ossie_metric: net_revenue\n"
        f"attestation_sha256: {attest_sha}\n"
        "---\n\n"
        f"{body.strip()}\n"
    )
    okf_path = repo_root / rel_okf_path
    okf_path.parent.mkdir(parents=True, exist_ok=True)
    okf_path.write_text(okf_content, encoding="utf-8", newline="\n")
    doc_sha = _lf_sha256(okf_content)
    return okf_path, ossie_path, doc_sha, ossie_sha


def _seed_sample_okf_repo(repo_root: Path) -> dict[str, Any]:
    net_rev_yaml = (
        'version: "1.0"\n'
        'standard: "apache-ossie"\n'
        'model: "finance_revenue"\n'
        'domain: "finance"\n'
        'base_table: "fact_ledger"\n'
        'freshness_column: "updated_at"\n'
        "metrics:\n"
        "  net_revenue:\n"
        '    sql: "SUM(gross_amount - refund_amount)"\n'
    )
    inv_yaml = (
        'version: "1.0"\n'
        'standard: "apache-ossie"\n'
        'model: "supply_chain_inventory"\n'
        'domain: "supply_chain"\n'
        'base_table: "fact_inventory"\n'
        'freshness_column: "snapshot_at"\n'
        "metrics:\n"
        "  inventory_at_risk_usd:\n"
        '    sql: "SUM(at_risk_usd)"\n'
    )

    okf1, ossie1, doc_sha1, ossie_sha1 = _write_okf_pair(
        repo_root,
        rel_okf_path="okf/finance/net_revenue.md",
        concept_id="concept.net_revenue",
        title="Net Revenue Policy",
        ossie_rel_path="ossie/finance_revenue.yaml",
        ossie_yaml=net_rev_yaml,
        body=(
            "# Net Revenue Policy\n\n"
            "## Mandatory Governance Rules\n"
            "Net Revenue subtracts customer refunds and credit memos from recognized gross revenue.\n"
            "Internal sandbox test accounts must always be excluded from Net Revenue calculations.\n"
            "Only posted ledger entries are counted after controller sign-off and reconciliation.\n"
        ),
    )
    okf2, ossie2, doc_sha2, ossie_sha2 = _write_okf_pair(
        repo_root,
        rel_okf_path="okf/supply_chain/inventory_at_risk.md",
        concept_id="concept.inventory_at_risk",
        title="Inventory At Risk",
        ossie_rel_path="ossie/supply_chain_inventory.yaml",
        ossie_yaml=inv_yaml,
        body=(
            "# Inventory At Risk\n\n"
            "## Supply Chain Controls\n"
            "Inventory at risk tracks warehouse stockout exposure across active distribution centers.\n"
        ),
    )
    return {
        "repo_root": repo_root,
        "okf_dir": repo_root / "okf",
        "concepts": {
            "concept.net_revenue": {
                "okf_path": okf1,
                "ossie_path": ossie1,
                "doc_sha": doc_sha1,
                "ossie_sha": ossie_sha1,
            },
            "concept.inventory_at_risk": {
                "okf_path": okf2,
                "ossie_path": ossie2,
                "doc_sha": doc_sha2,
                "ossie_sha": ossie_sha2,
            },
        },
    }


def test_okf_ingest_and_citation_verifier_populates_doc_level_okf_sha256(tmp_path: Path) -> None:
    repo_root = tmp_path / "stp_repo"
    seeded = _seed_sample_okf_repo(repo_root)
    expected_doc_sha = seeded["concepts"]["concept.net_revenue"]["doc_sha"]

    index = HybridIndex(db_path=":memory:", embedder_provider="local")
    adapter = OKFCorpusAdapter(index)
    records = adapter.ingest_okf_directory(seeded["okf_dir"])

    assert len(records) == 2
    assert adapter.manifest["concept.net_revenue"].okf_sha256 == expected_doc_sha

    # Verify CRLF vs LF normalization matches OKFConcept.doc_sha256 byte-for-byte
    db_row = index.conn.execute(
        "SELECT sha256 FROM documents WHERE doc_id = ?", ("concept.net_revenue",)
    ).fetchone()
    assert db_row is not None
    assert str(db_row["sha256"]) == expected_doc_sha

    verifier = CitationVerifier(index, okf_adapter=adapter)
    response = verifier.answer_and_verify(
        "How is Net Revenue calculated with refunds and internal sandbox test accounts?"
    )
    assert response.abstained is False
    assert response.okf_sha256 == expected_doc_sha
    assert response.claims
    supported_claims = [c for c in response.claims if c.supported and c.provenance is not None]
    assert supported_claims
    # QueryResponse.okf_sha256 must be the document-level OKF sha256, NOT sentence-level provenance sha256
    assert response.okf_sha256 != supported_claims[0].provenance.sha256

    # Also resolves from documents.sha256 when okf_adapter is omitted
    verifier_no_adapter = CitationVerifier(index, okf_adapter=None)
    response_db = verifier_no_adapter.answer_and_verify(
        "How is Net Revenue calculated with refunds and internal sandbox test accounts?"
    )
    assert response_db.abstained is False
    assert response_db.okf_sha256 == expected_doc_sha

    # Out-of-corpus unanswerable query abstains and leaves okf_sha256 unset
    abstained_resp = verifier.answer_and_verify(
        "What is the Basel III minimum CET1 ratio for European telecommunications carriers?"
    )
    assert abstained_resp.abstained is True
    assert abstained_resp.okf_sha256 is None


def test_non_okf_document_leaves_okf_sha256_none() -> None:
    index = HybridIndex(db_path=":memory:", embedder_provider="local")
    index.ingest_document(
        doc_id="runbook_cache",
        title="Cache Runbook",
        content=(
            "# Cache Runbook\n\n"
            "## Eviction Policy\n"
            "LRU cache eviction purges stale session entries after thirty minutes of inactivity.\n"
        ),
        rebuild_vectors=True,
    )
    verifier = CitationVerifier(index)
    resp = verifier.answer_and_verify("When does LRU cache eviction purge stale session entries?")
    assert resp.abstained is False
    assert resp.okf_sha256 is None


def test_verify_corpus_parity_and_sync_okf_directory(tmp_path: Path) -> None:
    repo_root = tmp_path / "stp_repo"
    seeded = _seed_sample_okf_repo(repo_root)
    okf_dir = seeded["okf_dir"]
    net_rev_path: Path = seeded["concepts"]["concept.net_revenue"]["okf_path"]
    old_sha = seeded["concepts"]["concept.net_revenue"]["doc_sha"]

    index = HybridIndex(db_path=":memory:", embedder_provider="local")
    adapter = OKFCorpusAdapter(index)
    adapter.ingest_okf_directory(okf_dir)

    initial_parity = adapter.verify_corpus_parity(okf_dir)
    assert initial_parity["parity_ok"] is True
    assert initial_parity["checked_concepts"] == 2
    assert initial_parity["drifted_concepts"] == []
    assert initial_parity["missing_concepts"] == []
    assert initial_parity["diagnostics"] == []

    # Introduce drift on disk in net_revenue.md and add a new unindexed OKF concept
    updated_md = net_rev_path.read_text(encoding="utf-8") + "\nUpdated audit rule for Q4 close.\n"
    net_rev_path.write_text(updated_md, encoding="utf-8", newline="\n")
    new_net_rev_sha = compute_sha256(updated_md.replace("\r\n", "\n"))

    new_concept_okf, _, new_concept_sha, _ = _write_okf_pair(
        repo_root,
        rel_okf_path="okf/finance/gross_margin.md",
        concept_id="concept.gross_margin",
        title="Gross Margin",
        ossie_rel_path="ossie/finance_revenue.yaml",
        ossie_yaml=(repo_root / "ossie/finance_revenue.yaml").read_text(encoding="utf-8"),
        body="# Gross Margin\n\nGross margin equals net revenue minus COGS divided by net revenue.\n",
    )
    assert new_concept_okf.exists()

    drift_report = adapter.verify_corpus_parity(okf_dir)
    assert drift_report["parity_ok"] is False
    assert drift_report["drifted_concepts"] == ["concept.net_revenue"]
    assert drift_report["missing_concepts"] == ["concept.gross_margin"]

    diags_by_cid = {d["concept_id"]: d for d in drift_report["diagnostics"]}
    assert diags_by_cid["concept.net_revenue"]["source"] == "vericite-rag"
    assert diags_by_cid["concept.net_revenue"]["issue_type"] == "drift"
    assert diags_by_cid["concept.net_revenue"]["expected_okf_sha256"] == new_net_rev_sha
    assert diags_by_cid["concept.net_revenue"]["actual_okf_sha256"] == old_sha

    assert diags_by_cid["concept.gross_margin"]["source"] == "vericite-rag"
    assert diags_by_cid["concept.gross_margin"]["issue_type"] == "abstention"
    assert diags_by_cid["concept.gross_margin"]["expected_okf_sha256"] == new_concept_sha
    assert diags_by_cid["concept.gross_margin"]["actual_okf_sha256"] is None

    # Remove inventory_at_risk.md and sync -> manifest & index must reflect live directory
    seeded["concepts"]["concept.inventory_at_risk"]["okf_path"].unlink()
    sync_result = adapter.sync_okf_directory(okf_dir)
    assert sync_result["synced_count"] == 2
    assert set(sync_result["manifest"].keys()) == {"concept.net_revenue", "concept.gross_margin"}
    assert sync_result["doc_sha256"]["concept.net_revenue"] == new_net_rev_sha
    assert sync_result["doc_sha256"]["concept.gross_margin"] == new_concept_sha
    assert "concept.inventory_at_risk" not in adapter.manifest

    post_sync_parity = adapter.verify_corpus_parity(okf_dir)
    assert post_sync_parity["parity_ok"] is True
    assert post_sync_parity["drifted_concepts"] == []
    assert post_sync_parity["missing_concepts"] == []

    # Top-level helper wrappers also work on shared HybridIndex
    top_sync = sync_okf_directory(okf_dir, index=index)
    assert top_sync["synced_count"] == 2
    assert verify_corpus_parity(okf_dir, index=index)["parity_ok"] is True


class _PureASGICompatTrustMiddleware:
    """Pure-ASGI TrustPlaneMiddleware-compatible test double supporting create_fastapi_middleware()."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.drifted = False
        self.drift_detail = "DRIFT_BLOCKED: concept.net_revenue attestation mismatch"

    def _catalog_digest(self) -> str:
        pairs: list[tuple[str, str]] = []
        for md_path in sorted((self.repo_root / "okf").rglob("*.md")):
            raw = md_path.read_text(encoding="utf-8").replace("\r\n", "\n")
            cid = md_path.stem
            for line in raw.splitlines():
                if line.startswith("id:"):
                    cid = line.split(":", 1)[1].strip()
                    break
            pairs.append((cid, _lf_sha256(raw)))
        if len(pairs) == 1:
            return pairs[0][1]
        return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()

    def create_fastapi_middleware(self) -> type[Any]:
        parent = self

        class _ASGIGuard:
            def __init__(self, app: Any) -> None:
                self.app = app

            async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
                if scope.get("type") != "http" or not str(scope.get("path", "")).startswith("/v1/"):
                    await self.app(scope, receive, send)
                    return

                if parent.drifted:
                    body = json.dumps(
                        {"status": "DRIFT_BLOCKED", "detail": parent.drift_detail}
                    ).encode("utf-8")
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 409,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii")),
                                (b"x-semantic-trust-verified", b"false"),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body, "more_body": False})
                    return

                digest = parent._catalog_digest()

                async def send_wrapper(message: dict[str, Any]) -> None:
                    if message.get("type") == "http.response.start":
                        headers = list(message.get("headers") or [])
                        headers.append((b"x-semantic-trust-verified", b"true"))
                        headers.append((b"x-okf-sha256", digest.encode("ascii")))
                        message = {**message, "headers": headers}
                    await send(message)

                await self.app(scope, receive, send_wrapper)

        return _ASGIGuard


def test_api_endpoints_with_trust_middleware_headers_sync_parity_and_409_drift(
    tmp_path: Path,
) -> None:
    repo_root = tmp_path / "stp_repo"
    seeded = _seed_sample_okf_repo(repo_root)
    okf_dir = seeded["okf_dir"]
    mw_obj = _PureASGICompatTrustMiddleware(repo_root)

    app = create_app(
        db_path=":memory:",
        embedder_provider="local",
        trust_middleware=mw_obj,
        okf_dir=okf_dir,
    )
    client = TestClient(app)

    # /v1/okf/parity returns parity_ok=True and injects trust headers
    parity_resp = client.get("/v1/okf/parity")
    assert parity_resp.status_code == 200
    assert parity_resp.headers["x-semantic-trust-verified"] == "true"
    assert parity_resp.headers["x-okf-sha256"] == mw_obj._catalog_digest()
    assert parity_resp.json()["parity_ok"] is True

    # Edit net_revenue.md on disk (keeping ossie attestation consistent) -> parity detects drift
    net_rev_path: Path = seeded["concepts"]["concept.net_revenue"]["okf_path"]
    updated_md = net_rev_path.read_text(encoding="utf-8") + "\nRefunds and credit memos reduce revenue.\n"
    net_rev_path.write_text(updated_md, encoding="utf-8", newline="\n")
    expected_new_doc_sha = _lf_sha256(updated_md)

    drifted_parity = client.get("/v1/okf/parity")
    assert drifted_parity.status_code == 200
    assert drifted_parity.json()["parity_ok"] is False
    assert drifted_parity.json()["drifted_concepts"] == ["concept.net_revenue"]

    # POST /v1/okf/sync re-indexes and updates live manifest
    sync_resp = client.post("/v1/okf/sync", json={})
    assert sync_resp.status_code == 200
    assert sync_resp.headers["x-semantic-trust-verified"] == "true"
    sync_body = sync_resp.json()
    assert sync_body["synced_count"] == 2
    assert sync_body["doc_sha256"]["concept.net_revenue"] == expected_new_doc_sha

    # POST /v1/query returns the synced doc-level okf_sha256
    q_resp = client.post(
        "/v1/query",
        json={"query": "How does Net Revenue handle refunds and internal sandbox test accounts?"},
    )
    assert q_resp.status_code == 200
    assert q_resp.headers["x-semantic-trust-verified"] == "true"
    assert q_resp.json()["abstained"] is False
    assert q_resp.json()["okf_sha256"] == expected_new_doc_sha

    # Trigger attestation drift in middleware -> /v1/* endpoints fail closed with 409
    mw_obj.drifted = True
    blocked_query = client.post("/v1/query", json={"query": "Net Revenue?"})
    assert blocked_query.status_code == 409
    assert blocked_query.headers["x-semantic-trust-verified"] == "false"
    assert blocked_query.json()["status"] == "DRIFT_BLOCKED"

    blocked_parity = client.get("/v1/okf/parity")
    assert blocked_parity.status_code == 409
    assert blocked_parity.json()["status"] == "DRIFT_BLOCKED"

    # Non-/v1/ route (/health) stays reachable
    health_resp = client.get("/health")
    assert health_resp.status_code == 200


def test_api_pure_asgi_fallback_middleware_when_pyyaml_absent(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    repo_root = tmp_path / "stp_repo"
    seeded = _seed_sample_okf_repo(repo_root)
    okf_dir = seeded["okf_dir"]

    # Exercise both direct fallback ASGI class injection and env-var auto-wiring
    fallback_cls = _build_fallback_asgi_middleware(repo_root)
    app = create_app(
        db_path=":memory:",
        embedder_provider="local",
        trust_middleware=fallback_cls,
        okf_dir=okf_dir,
    )
    client = TestClient(app)

    ok_resp = client.get("/v1/okf/parity")
    assert ok_resp.status_code == 200
    assert ok_resp.headers["x-semantic-trust-verified"] == "true"
    assert len(ok_resp.headers["x-okf-sha256"]) == 64

    # Mutate Ossie YAML without re-attesting OKF frontmatter -> fallback ASGI blocks with 409
    ossie_path: Path = seeded["concepts"]["concept.net_revenue"]["ossie_path"]
    ossie_path.write_text(
        ossie_path.read_text(encoding="utf-8") + "  # unattested drift\n",
        encoding="utf-8",
        newline="\n",
    )

    drift_resp = client.get("/v1/okf/parity")
    assert drift_resp.status_code == 409
    assert drift_resp.headers["x-semantic-trust-verified"] == "false"
    assert drift_resp.json()["status"] == "DRIFT_BLOCKED"

    # Also test env-var auto-wiring fallback when VERICITE_TRUST_MIDDLEWARE=1
    monkeypatch.setenv("VERICITE_TRUST_MIDDLEWARE", "1")
    monkeypatch.delenv("SEMANTIC_TRUST_PLANE_REPO", raising=False)
    # Seed a clean, attested sibling repo so this check does not depend on a real
    # `semantic-trust-plane` checkout existing next to this repo (absent in CI).
    sibling_root = tmp_path / "clean_stp_repo"
    _seed_sample_okf_repo(sibling_root)
    monkeypatch.setattr(
        "vericite_rag.api.resolve_semantic_trust_plane",
        lambda repo_root=sibling_root: {
            "resolved": True,
            "mode": "local",
            "repo_root": repo_root,
            "remote_url": None,
        },
    )
    sibling_app = create_app(db_path=":memory:", embedder_provider="local", okf_dir=okf_dir)
    sibling_client = TestClient(sibling_app)
    sibling_ok = sibling_client.get("/v1/okf/parity")
    assert sibling_ok.status_code == 200
    assert sibling_ok.headers["x-semantic-trust-verified"] == "true"
    assert len(sibling_ok.headers["x-okf-sha256"]) == 64

    # When resolved repo_root is the drifted repo, env-var auto-wiring falls back to pure-ASGI and blocks 409
    monkeypatch.setattr(
        "vericite_rag.api.resolve_semantic_trust_plane",
        lambda repo_root=repo_root: {
            "resolved": True,
            "mode": "local",
            "repo_root": repo_root,
            "remote_url": None,
        },
    )
    auto_app = create_app(db_path=":memory:", embedder_provider="local", okf_dir=okf_dir)
    auto_client = TestClient(auto_app)
    auto_drift = auto_client.post("/v1/okf/sync", json={})
    assert auto_drift.status_code == 409
    assert auto_drift.json()["status"] == "DRIFT_BLOCKED"
