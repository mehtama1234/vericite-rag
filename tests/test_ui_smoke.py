"""Browser smoke test for the Signal-Desk workbench UI against a live in-process server.

Skipped unless the optional `e2e` extra is installed (`pip install -e ".[e2e]"` and
`playwright install chromium`). Set VERICITE_E2E_CHROMIUM to use an existing Chromium binary.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

from vericite_rag.api import create_app

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
PAGES = ["home", "how", "evidence", "app", "deck", "test"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def base_url():
    port = _free_port()
    app = create_app(db_path=":memory:", corpus_dir=CORPUS_DIR)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started, "server did not start"
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        exe = os.getenv("VERICITE_E2E_CHROMIUM")
        try:
            b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        except sync_api.Error as exc:  # browser binary not installed
            pytest.skip(f"Chromium unavailable: {exc}")
        yield b
        b.close()


def _page(browser, errors: list[str], allow: tuple[str, ...] = ()):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    page.on(
        "console",
        lambda m: m.type == "error" and not any(a in m.text for a in allow) and errors.append(m.text),
    )
    return page


def test_every_page_loads_without_console_errors(browser, base_url):
    errors: list[str] = []
    page = _page(browser, errors)
    for name in PAGES:
        page.goto(f"{base_url}#{name}")
        page.wait_for_selector(f'[data-page="{name}"]:not([hidden])')
    page.goto(f"{base_url}#no-such-page")
    page.wait_for_selector('[data-page="404"]:not([hidden])')
    # Home's live verdict and the header health both come from the real API.
    page.goto(base_url)
    page.wait_for_selector("#readout .big", timeout=20000)
    page.wait_for_function("document.querySelector('#healthText').textContent.includes('docs')")
    assert errors == []
    page.close()


def test_workbench_states_come_from_real_requests(browser, base_url):
    errors: list[str] = []
    # The only expected console line is the browser's own log of the deliberate 422 below.
    page = _page(browser, errors, allow=("status of 422",))
    page.goto(f"{base_url}#app")

    # empty
    page.wait_for_selector("#out >> text=No query yet")

    # loading: hold the real request until the skeleton has been seen
    release = threading.Event()

    def hold(route):
        release.wait(5)
        route.continue_()

    page.route("**/v1/query", hold)
    page.click('[data-p="0"]')
    page.wait_for_selector("#out .sk")
    release.set()
    page.unroute("**/v1/query")

    # populated
    page.wait_for_selector("#claimsT", timeout=20000)
    assert "VERIFIED" in page.text_content("#out .stamp")
    assert page.text_content("#claimsT tbody tr td:nth-child(4)").startswith("sqlite_fts5_bm25_internals")

    # error: the server rejects an out-of-range threshold with 422
    page.fill("#thr", "2")
    page.click("#run")
    page.wait_for_selector("#retry")
    assert "422" in page.text_content("#out")

    # retry with a corrected value recovers
    page.fill("#thr", "0.32")
    page.click("#retry")
    page.wait_for_selector("#out .stamp", timeout=20000)

    assert errors == []
    page.close()
