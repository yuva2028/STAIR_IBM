"""
tests/test_phase3_integration.py
────────────────────────────────
Verifies STAIR V3 Phase 3 backend service modes (DEMO, MOCK, LIVE COLAB),
Colab HTTP proxy error/timeout handling, and real registry alias resolution.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import BackendSettings  # noqa: E402
from app.schemas import RetrievalRequest  # noqa: E402
from app.services.stair_service import (  # noqa: E402
    ColabConnectionError,
    LiveColabStairService,
    MockStairService,
    get_stair_service,
)
from src.stair.retriever import STAIRRetriever  # noqa: E402
from src.stair.section_fetcher import SectionFetcher  # noqa: E402


class _StubColabHandler(BaseHTTPRequestHandler):
    mode: str = "success"
    expected_api_key: str = "test-secret"
    delay_seconds: float = 0.0

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _check_auth(self) -> bool:
        if self.expected_api_key:
            return self.headers.get("X-STAIR-API-Key") == self.expected_api_key
        return True

    def do_GET(self) -> None:
        if self.path == "/health":
            if not self._check_auth():
                self.send_response(401)
                self.end_headers()
                return
            payload = {
                "status": "ok",
                "model_loaded": True,
                "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                "adapter_path": "/content/drive/MyDrive/STAIR_Artifacts_V3/adapters/stair-v3-final",
                "adapter_exists": True,
                "precision": "FP16",
                "sections_indexed": 777,
                "aliases_loaded": 777,
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_response(404)
            self.end_headers()
            return

        if not self._check_auth():
            self.send_response(401)
            self.end_headers()
            return

        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        question = body.get("question", "")

        if self.mode == "alias_fail":
            payload = {
                "question": question,
                "predicted_alias": "ZZZZ",
                "resolved_section_id": None,
                "section_title": None,
                "chapter": None,
                "page": None,
                "retrieved_content": None,
                "raw_model_output": "Target Section Alias: ZZZZ",
                "status": "alias_resolution_failed",
                "error": "Predicted alias 'ZZZZ' not found in 777-section registry.",
                "latency_ms": 1420,
            }
        else:
            payload = {
                "question": question,
                "predicted_alias": "Bi",
                "resolved_section_id": "sec_0042_derivatives_and_differentiation",
                "section_title": "Derivatives and Differentiation",
                "chapter": "Preliminaries",
                "page": 85,
                "retrieved_content": "2.4.1 Derivatives and Differentiation — scalar derivative definition.",
                "raw_model_output": "Target Section Alias: Bi",
                "status": "success",
                "error": None,
                "latency_ms": 1650,
            }

        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_real_v3_alias_parsing_and_section_resolution() -> None:
    retriever = STAIRRetriever(
        use_compact_toc=True,
        use_alias_format=True,
        load_model=False,
    )
    fetcher = SectionFetcher()

    assert len(retriever.valid_section_ids) == 777
    assert len(retriever.alias_to_id) == 777
    assert "Document Table of Contents:" in retriever.format_prompt("Explain gradient descent")

    alias, _ = retriever.parse_model_output("Target Section Alias: Bi")
    assert alias == "Bi"
    resolved_id = retriever.resolve_section_id(alias)
    assert resolved_id == "sec_0042_derivatives_and_differentiation"
    assert resolved_id in retriever.valid_section_ids

    sec_meta = retriever.by_id[resolved_id]
    try:
        fetched = fetcher.fetch_section(resolved_id)
    except KeyError:
        fetched = fetcher.fetch_by_title(
            sec_meta.get("title", ""),
            chapter_title=sec_meta.get("chapter_title"),
        )
    assert fetched is not None
    assert fetched.section_title == "Derivatives and Differentiation"
    assert fetched.page == 85
    assert len(fetched.text) > 100

    bad_alias, _ = retriever.parse_model_output("Target Section Alias: ZZZZ")
    bad_resolved = retriever.resolve_section_id(bad_alias)
    assert bad_resolved not in retriever.valid_section_ids


def test_demo_and_mock_services_do_not_invent_confidence() -> None:
    for mode in ("demo", "mock"):
        svc = MockStairService(mode=mode)
        health = svc.health()
        assert health.mode == mode
        assert health.modelConnected is False

        res = svc.retrieve(RetrievalRequest(question="Explain derivatives"))
        assert res.isDemo is True
        assert res.mode == mode
        assert res.confidence is None

    sections = MockStairService(mode="mock").get_sections()
    assert sections.totalNodes == 1037
    assert sections.leafSections == 777
    assert sections.isSample is False


def test_live_colab_proxy_success_alias_failure_and_disconnect() -> None:
    _StubColabHandler.mode = "success"
    _StubColabHandler.delay_seconds = 0.0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubColabHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cfg = BackendSettings(
            service_mode="live",
            colab_url=f"http://127.0.0.1:{port}",
            colab_api_key="test-secret",
            colab_timeout_seconds=2.0,
        )
        svc = LiveColabStairService(settings=cfg)

        health = svc.health()
        assert health.mode == "live"
        assert health.modelConnected is True
        assert health.colabStatus == "online"
        assert health.precision == "FP16"

        # 1. Resolved live prediction
        ok_res = svc.retrieve(RetrievalRequest(question="Explain gradient descent"))
        assert ok_res.isDemo is False
        assert ok_res.mode == "live"
        assert ok_res.resolutionStatus == "resolved"
        assert ok_res.sectionAlias == "Bi"
        assert ok_res.sectionId == "sec_0042_derivatives_and_differentiation"
        assert ok_res.pdfPage == "pp. 85–88"
        assert ok_res.confidence is None

        # 2. Alias resolution failure is surfaced explicitly without fallback fabrication
        _StubColabHandler.mode = "alias_fail"
        fail_res = svc.retrieve(RetrievalRequest(question="Unknown topic"))
        assert fail_res.isDemo is False
        assert fail_res.resolutionStatus == "failed"
        assert fail_res.predictedSection is None
        assert fail_res.sectionId is None
        assert fail_res.sectionAlias == "ZZZZ"
        assert "777-section registry" in (fail_res.error or "")

        # 3. Timeout handling
        _StubColabHandler.mode = "success"
        _StubColabHandler.delay_seconds = 2.5
        slow_cfg = BackendSettings(
            service_mode="live",
            colab_url=f"http://127.0.0.1:{port}",
            colab_api_key="test-secret",
            colab_timeout_seconds=0.3,
        )
        slow_svc = LiveColabStairService(settings=slow_cfg)
        with pytest.raises(ColabConnectionError) as exc_info:
            slow_svc.retrieve(RetrievalRequest(question="Timeout check"))
        assert exc_info.value.status_code == 504
    finally:
        server.shutdown()
        server.server_close()

    # 4. Disconnected runtime handling after server shutdown
    disconnected_health = svc.health()
    assert disconnected_health.mode == "live"
    assert disconnected_health.modelConnected is False
    assert disconnected_health.colabStatus == "offline"

    with pytest.raises(ColabConnectionError) as disc_exc:
        svc.retrieve(RetrievalRequest(question="After disconnect"))
    assert disc_exc.value.status_code == 503


def test_unconfigured_live_mode_and_mode_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STAIR_SERVICE_MODE", "live")
    monkeypatch.setenv("STAIR_COLAB_URL", "")
    svc = get_stair_service()
    assert isinstance(svc, LiveColabStairService)
    health = svc.health()
    assert health.colabConfigured is False
    assert health.colabStatus == "unconfigured"
    assert health.modelConnected is False
