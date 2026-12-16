"""
STAIR V3 Service Abstraction Layer.

Supports three distinct operating modes:
1. `demo`: Demonstration mode returning curated client/server demo previews.
2. `mock`: Mock Backend mode serving isolated mock payloads from `app.mock_data`.
3. `live`: Live Colab mode forwarding inference requests to a Google Colab
   FastAPI runtime (`STAIR_COLAB_URL`) hosting the trained Qwen2.5-0.5B + LoRA adapter.

Never hardcodes secrets or silently presents mock outputs as live predictions.
"""

from __future__ import annotations

import json
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

from app import corpus_manager, mock_data
from app.config import BackendSettings, get_backend_settings
from app.schemas import (
    ApiHealthResponse,
    BM25BaselineHit,
    CompareRetrievalPayload,
    CorpusResetPayload,
    DataQualityPayload,
    EvaluationPayload,
    FlatRagHit,
    GroundedAnswerPayload,
    KnowledgeDataset,
    PdfUploadPayload,
    ProjectStatsPayload,
    RetrievalRequest,
    RetrievalResult,
    SectionContentPayload,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class ColabConnectionError(RuntimeError):
    """Raised when the configured Colab inference runtime is disconnected, timed out, or unconfigured."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def _build_grounded_answer(
    question: str,
    content: str | None,
    section_title: str | None,
    chapter_title: str = "",
    page: int = 1,
    end_page: int = 1,
    section_id: str | None = None,
) -> GroundedAnswerPayload | None:
    if not content or not content.strip() or not section_title:
        return None
    try:
        from stair.generation.answer import GroundedAnswerGenerator

        gen = GroundedAnswerGenerator(use_ollama=False)
        res = gen.generate(
            question=question,
            context=content,
            section_title=section_title,
            chapter_title=chapter_title,
            page=page,
            end_page=end_page,
            section_id=section_id,
        )
        return GroundedAnswerPayload(
            answer=res.answer,
            citation=res.citation,
            sourceSectionId=res.source_section_id,
            sourceTitle=res.source_title,
            generationMode=res.generation_mode,
            faithfulnessProxy=res.faithfulness_proxy,
        )
    except Exception:
        return None


def _parse_page_span(pdf_page: str | None) -> tuple[int, int]:
    if not pdf_page:
        return 1, 1
    import re

    nums = [int(n) for n in re.findall(r"\d+", pdf_page)]
    if not nums:
        return 1, 1
    return nums[0], nums[-1]


class StairServiceProtocol(Protocol):
    def health(self) -> ApiHealthResponse: ...
    def get_project_stats(self) -> ProjectStatsPayload: ...
    def retrieve(self, request: RetrievalRequest) -> RetrievalResult: ...
    def compare_with_bm25(self, request: RetrievalRequest) -> CompareRetrievalPayload: ...
    def get_sections(self) -> KnowledgeDataset: ...
    def get_section_content(self, section_id: str) -> SectionContentPayload | None: ...
    def get_evaluation(self) -> EvaluationPayload: ...
    def get_data_quality(self) -> DataQualityPayload: ...
    def upload_pdf(self, pdf_bytes: bytes, filename: str) -> PdfUploadPayload: ...
    def reset_corpus(self) -> CorpusResetPayload: ...


class MockStairService:
    """Serves isolated demonstration / mock backend data without GPU inference."""

    def __init__(self, mode: Literal["demo", "mock"] = "mock") -> None:
        self.mode = mode

    def health(self) -> ApiHealthResponse:
        return ApiHealthResponse(
            status="ok",
            service=(
                "STAIR FastAPI Backend (Demo Mode)"
                if self.mode == "demo"
                else "STAIR FastAPI Backend (Mock Backend Mode)"
            ),
            mode=self.mode,
            modelConnected=False,
            colabConfigured=False,
            colabStatus="not_applicable",
            message=(
                "FastAPI backend is running with isolated mock data. "
                "Trained Qwen2.5-0.5B LoRA model is not connected."
            ),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def get_project_stats(self) -> ProjectStatsPayload:
        return ProjectStatsPayload(**mock_data.MOCK_PROJECT_STATS)

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        mode_label = "DEMO MODE" if self.mode == "demo" else "MOCK BACKEND MODE"

        # If user uploaded a custom PDF textbook/paper, query that uploaded corpus directly
        active_upload = corpus_manager.get_active_corpus()
        if active_upload is not None:
            started = time.perf_counter()
            retriever, _ = corpus_manager.get_active_hybrid_and_flat_indices()
            hits = retriever.search(request.question, top_k=1)
            elapsed_ms = max(1, int((time.perf_counter() - started) * 1000))
            if hits:
                top = hits[0]
                page_str = (
                    f"pp. {top.page}–{top.end_page}" if top.end_page > top.page else f"p. {top.page}"
                )
                content_obj = mock_data.load_section_content_by_id(top.section_id)
                full_text = (
                    (content_obj or {}).get("normalizedText")
                    or (content_obj or {}).get("reconstructedText")
                    or top.snippet
                )
                grounded = _build_grounded_answer(
                    question=request.question,
                    content=full_text,
                    section_title=top.title,
                    chapter_title=top.chapter_title,
                    page=top.page,
                    end_page=top.end_page,
                    section_id=top.section_id,
                )
                return RetrievalResult(
                    isDemo=False,
                    mode=self.mode,
                    resolutionStatus="resolved",
                    demoNotice=(
                        f"UPLOADED PDF MODE ({active_upload['filename']}): "
                        "Retrieved via local V5 Hybrid (BM25 + Dense RRF) over the uploaded PDF."
                    ),
                    question=request.question,
                    predictedSection=top.title,
                    sectionId=top.section_id,
                    sectionAlias=top.alias or None,
                    chapter=top.chapter_title,
                    hierarchyPath=top.hierarchy_path,
                    pdfPage=page_str,
                    retrievedContent=full_text[:2000],
                    groundedAnswer=grounded,
                    predictionStatus="Uploaded PDF Hybrid Retrieval",
                    fallbackUsed=False,
                    latencyMs=elapsed_ms,
                    confidence=None,
                    matchScoreLabel=f"Uploaded PDF Hybrid RRF ({top.rrf_score:.4f})",
                )

        q_lower = request.question.lower()
        best_preset = None
        best_score = 0

        for preset in mock_data.DEMO_RETRIEVAL_PRESETS:
            score = sum(1 for kw in preset["keywords"] if kw in q_lower)
            if score > best_score:
                best_score = score
                best_preset = preset

        if best_preset and best_score > 0:
            p_start, p_end = _parse_page_span(best_preset["pdfPage"])
            grounded = _build_grounded_answer(
                question=request.question,
                content=best_preset["retrievedContent"],
                section_title=best_preset["predictedSection"],
                chapter_title=best_preset["chapter"],
                page=p_start,
                end_page=p_end,
                section_id=best_preset["sectionId"],
            )
            return RetrievalResult(
                isDemo=True,
                mode=self.mode,
                resolutionStatus="resolved",
                demoNotice=(
                    f"{mode_label}: Response generated from FastAPI mock data. "
                    "Live Qwen2.5-0.5B + LoRA model is not connected."
                ),
                question=request.question,
                predictedSection=best_preset["predictedSection"],
                sectionId=best_preset["sectionId"],
                sectionAlias=best_preset["sectionAlias"],
                chapter=best_preset["chapter"],
                hierarchyPath=best_preset["hierarchyPath"],
                pdfPage=best_preset["pdfPage"],
                retrievedContent=best_preset["retrievedContent"],
                groundedAnswer=grounded,
                predictionStatus=(
                    "Fallback Resolution (Mock)"
                    if best_preset["fallbackUsed"]
                    else "Valid Leaf Prediction (Mock)"
                ),
                fallbackUsed=best_preset["fallbackUsed"],
                latencyMs=1840,
                confidence=None,
                matchScoreLabel=f"Mock Backend Preset ({best_preset['sectionAlias']})",
            )

        fallback_text = (
            "1.2.2 Models — Computational machinery for ingesting data of one type and "
            "producing predictions of a possibly different type."
        )
        return RetrievalResult(
            isDemo=True,
            mode=self.mode,
            resolutionStatus="resolved",
            demoNotice=(
                f"{mode_label}: Simulated FastAPI fallback resolution. "
                "Switch to LIVE COLAB mode with STAIR_COLAB_URL configured for real model outputs."
            ),
            question=request.question,
            predictedSection="Models",
            sectionId="sec_0006_models",
            sectionAlias="AG",
            chapter="Introduction",
            hierarchyPath=["Introduction", "Key Components", "Models"],
            pdfPage="p. 39",
            retrievedContent=fallback_text,
            groundedAnswer=_build_grounded_answer(
                question=request.question,
                content=fallback_text,
                section_title="Models",
                chapter_title="Introduction",
                page=39,
                end_page=39,
                section_id="sec_0006_models",
            ),
            predictionStatus="Fallback Resolution (Mock)",
            fallbackUsed=True,
            latencyMs=1937,
            confidence=None,
            matchScoreLabel="Mock Backend Fallback",
        )

    def get_sections(self) -> KnowledgeDataset:
        return KnowledgeDataset(**mock_data.load_mock_sections())

    def get_section_content(self, section_id: str) -> SectionContentPayload | None:
        item = mock_data.load_section_content_by_id(section_id)
        return SectionContentPayload(**item) if item else None

    def compare_with_bm25(self, request: RetrievalRequest) -> CompareRetrievalPayload:
        stair_res = self.retrieve(request)
        bm25_hits: list[BM25BaselineHit] = []
        flat_rag_hits: list[FlatRagHit] = []
        try:
            retriever, flat_index = corpus_manager.get_active_hybrid_and_flat_indices()
            for c in retriever.search(request.question, top_k=3):
                bm25_hits.append(
                    BM25BaselineHit(
                        sectionId=c.section_id,
                        alias=c.alias or None,
                        title=c.title,
                        chapterTitle=c.chapter_title,
                        page=c.page,
                        endPage=c.end_page,
                        bm25Score=round(float(c.bm25_score), 4),
                        snippet=c.snippet,
                    )
                )
            chunk_meta_by_id = {c["chunk_id"]: c for c in getattr(flat_index, "chunks", [])}
            for hit in flat_index.search(request.question, top_k=3):
                meta = chunk_meta_by_id.get(hit.chunk_id, {})
                flat_rag_hits.append(
                    FlatRagHit(
                        chunkId=hit.chunk_id,
                        sectionId=str(meta.get("section_id") or hit.chunk_id),
                        title=str(meta.get("title") or f"Pages {hit.start_page}–{hit.end_page}"),
                        chapterTitle=str(meta.get("chapter_title") or "Document Chunk"),
                        page=int(hit.start_page),
                        endPage=int(hit.end_page),
                        similarityScore=round(float(hit.score), 4),
                        snippet=" ".join(hit.text.split())[:220],
                    )
                )
        except Exception:
            pass

        return CompareRetrievalPayload(
            question=request.question,
            stairResult=stair_res,
            bm25TopHit=bm25_hits[0] if bm25_hits else None,
            bm25Candidates=bm25_hits,
            flatRagTopHit=flat_rag_hits[0] if flat_rag_hits else None,
            flatRagCandidates=flat_rag_hits,
        )

    def get_evaluation(self) -> EvaluationPayload:
        return EvaluationPayload(**mock_data.load_evaluation_with_rag_benchmark())

    def get_data_quality(self) -> DataQualityPayload:
        return DataQualityPayload(**mock_data.load_data_quality_with_v4_audit())

    def upload_pdf(self, pdf_bytes: bytes, filename: str) -> PdfUploadPayload:
        corpus = corpus_manager.ingest_uploaded_pdf(pdf_bytes=pdf_bytes, filename=filename)
        dataset = KnowledgeDataset(**corpus["tocTree"])
        return PdfUploadPayload(
            status="ok",
            filename=corpus["filename"],
            title=corpus["title"],
            totalPages=int(corpus["totalPages"]),
            totalNodes=int(corpus["totalNodes"]),
            leafSections=int(corpus["leafSections"]),
            tocSource=str(corpus["tocSource"]),
            message=(
                f"Extracted {corpus['totalNodes']} ToC nodes and {corpus['leafSections']} leaf sections "
                f"across {corpus['totalPages']} pages from '{corpus['filename']}'."
            ),
            dataset=dataset,
        )

    def reset_corpus(self) -> CorpusResetPayload:
        corpus_manager.reset_active_corpus()
        dataset = self.get_sections()
        return CorpusResetPayload(
            status="ok",
            message=(
                f"Restored canonical Dive into Deep Learning corpus "
                f"({dataset.totalNodes} ToC nodes / {dataset.leafSections} leaf sections)."
            ),
            dataset=dataset,
        )


class LiveColabStairService(MockStairService):
    """
    Proxies live retrieval inference and health checks to the Google Colab
    FastAPI server (`STAIR_COLAB_URL`) hosting the trained Qwen2.5-0.5B + LoRA adapter.
    """

    def __init__(self, settings: BackendSettings | None = None) -> None:
        super().__init__(mode="mock")
        self.settings = settings or get_backend_settings()
        self._registry_by_id: dict[str, dict[str, Any]] | None = None

    def _get_registry_index(self) -> dict[str, dict[str, Any]]:
        if self._registry_by_id is not None:
            return self._registry_by_id

        index: dict[str, dict[str, Any]] = {}
        if mock_data.REGISTRY_JSON_PATH.exists():
            entries = json.loads(mock_data.REGISTRY_JSON_PATH.read_text(encoding="utf-8"))
            for item in entries:
                sid = item.get("section_id")
                if sid:
                    index[sid] = item
        self._registry_by_id = index
        return index

    def _http_json(
        self,
        path: str,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        base_url = self.settings.colab_url
        if not base_url:
            raise ColabConnectionError(
                "STAIR_COLAB_URL is not configured in the FastAPI backend environment.",
                status_code=503,
            )

        url = f"{base_url}{path}"
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            # Prevents ngrok free-tier browser interstitial HTML responses
            "ngrok-skip-browser-warning": "true",
        }
        if self.settings.colab_api_key:
            headers["X-STAIR-API-Key"] = self.settings.colab_api_key

        data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url=url, data=data_bytes, headers=headers, method=method)
        effective_timeout = timeout if timeout is not None else self.settings.colab_timeout_seconds

        try:
            host = (urllib.parse.urlparse(url).hostname or "").lower()
            if host in {"127.0.0.1", "localhost", "::1"}:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                ctx = opener.open(req, timeout=effective_timeout)
            else:
                ctx = urllib.request.urlopen(req, timeout=effective_timeout)
            with ctx as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except urllib.error.HTTPError as err:
            err_body = ""
            try:
                err_body = err.read().decode("utf-8")[:300]
            except Exception:
                pass
            if err.code in (401, 403):
                raise ColabConnectionError(
                    "Colab inference endpoint rejected credentials (verify STAIR_COLAB_API_KEY).",
                    status_code=502,
                ) from err
            if err.code in (404, 502, 503, 504):
                raise ColabConnectionError(
                    f"Colab tunnel returned HTTP {err.code}. The temporary Colab runtime may be offline.",
                    status_code=503,
                ) from err
            raise ColabConnectionError(
                f"Colab inference HTTP {err.code}: {err_body or err.reason}",
                status_code=502,
            ) from err
        except (TimeoutError, socket.timeout) as err:
            raise ColabConnectionError(
                f"Colab inference timed out after {effective_timeout:.0f}s.",
                status_code=504,
            ) from err
        except urllib.error.URLError as err:
            raise ColabConnectionError(
                f"Unable to reach Colab inference endpoint ({err.reason}). Runtime may have disconnected.",
                status_code=503,
            ) from err
        except json.JSONDecodeError as err:
            raise ColabConnectionError(
                "Colab endpoint returned non-JSON response (tunnel may have expired).",
                status_code=502,
            ) from err

    def health(self) -> ApiHealthResponse:
        now = datetime.now(timezone.utc).isoformat()
        if not self.settings.colab_url:
            return ApiHealthResponse(
                status="ok",
                service="STAIR FastAPI Backend (Live Colab Mode — Unconfigured)",
                mode="live",
                modelConnected=False,
                colabConfigured=False,
                colabStatus="unconfigured",
                message="STAIR_COLAB_URL is not set. Start Colab inference server and configure backend/.env.",
                timestamp=now,
            )

        try:
            colab_health = self._http_json("/health", method="GET", timeout=8.0)
            loaded = bool(colab_health.get("model_loaded"))
            precision = colab_health.get("precision")
            return ApiHealthResponse(
                status="ok",
                service="STAIR FastAPI Backend (Live Colab Mode)",
                mode="live",
                modelConnected=loaded,
                colabConfigured=True,
                colabStatus="online" if loaded else "offline",
                precision=precision,
                message=(
                    f"Connected to live Qwen2.5-0.5B + LoRA Colab server ({precision or 'FP16'})."
                    if loaded
                    else "Colab server reachable, but model is not loaded."
                ),
                timestamp=now,
            )
        except ColabConnectionError as err:
            return ApiHealthResponse(
                status="ok",
                service="STAIR FastAPI Backend (Live Colab Mode — Disconnected)",
                mode="live",
                modelConnected=False,
                colabConfigured=True,
                colabStatus="offline",
                message=str(err),
                timestamp=now,
            )

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        started = time.perf_counter()
        colab_resp = self._http_json(
            "/predict",
            method="POST",
            payload={"question": request.question},
        )
        total_ms = int((time.perf_counter() - started) * 1000)

        status = colab_resp.get("status", "")
        raw_output = colab_resp.get("raw_model_output")
        predicted_alias = colab_resp.get("predicted_alias")
        resolved_id = colab_resp.get("resolved_section_id")

        if status != "success" or not resolved_id:
            return RetrievalResult(
                isDemo=False,
                mode="live",
                resolutionStatus="failed",
                demoNotice=(
                    "LIVE COLAB MODE: Model ran on Google Colab, but alias resolution failed against the 777-section registry."
                ),
                question=request.question,
                predictedSection=None,
                sectionId=None,
                sectionAlias=predicted_alias,
                chapter=None,
                hierarchyPath=[],
                pdfPage=None,
                retrievedContent=None,
                rawModelOutput=raw_output,
                predictionStatus="Alias Resolution Failed",
                fallbackUsed=False,
                latencyMs=int(colab_resp.get("latency_ms") or total_ms),
                confidence=None,
                matchScoreLabel="Live Colab · Unresolved Alias",
                error=colab_resp.get("error")
                or f"Predicted alias '{predicted_alias}' could not be resolved in section registry.",
            )

        reg_entry = self._get_registry_index().get(resolved_id, {})
        page_num = colab_resp.get("page")
        end_page = reg_entry.get("end_page")
        if isinstance(page_num, int):
            pdf_page = (
                f"pp. {page_num}–{end_page}"
                if isinstance(end_page, int) and end_page > page_num
                else f"p. {page_num}"
            )
        else:
            pdf_page = None

        hierarchy_path = reg_entry.get("hierarchy_path") or (
            [c for c in [colab_resp.get("chapter"), colab_resp.get("section_title")] if c]
        )

        sec_title = colab_resp.get("section_title") or reg_entry.get("title")
        chap_title = colab_resp.get("chapter") or reg_entry.get("chapter_title") or ""
        ret_content = colab_resp.get("retrieved_content")
        grounded = _build_grounded_answer(
            question=request.question,
            content=ret_content,
            section_title=sec_title,
            chapter_title=chap_title,
            page=page_num if isinstance(page_num, int) else 1,
            end_page=end_page if isinstance(end_page, int) else (page_num if isinstance(page_num, int) else 1),
            section_id=resolved_id,
        )

        return RetrievalResult(
            isDemo=False,
            mode="live",
            resolutionStatus="resolved",
            demoNotice="LIVE COLAB MODE: Response generated by fine-tuned Qwen2.5-0.5B-Instruct + LoRA.",
            question=request.question,
            predictedSection=sec_title,
            sectionId=resolved_id,
            sectionAlias=predicted_alias,
            chapter=chap_title or None,
            hierarchyPath=hierarchy_path,
            pdfPage=pdf_page,
            retrievedContent=ret_content,
            groundedAnswer=grounded,
            rawModelOutput=raw_output,
            predictionStatus="Live Model Prediction",
            fallbackUsed=False,
            latencyMs=int(colab_resp.get("latency_ms") or total_ms),
            confidence=None,
            matchScoreLabel=f"Live Colab Adapter ({predicted_alias})",
            error=None,
        )


class LiveHybridServerService(MockStairService):
    """
    Self-hosted live STAIR retrieval engine running directly on the FastAPI/Railway server.

    Answers ANY natural language question across all 777 boundary-reconstructed D2L
    sections (or custom uploaded PDFs) via Hybrid BM25 + Dense RRF + Grounded Answer
    synthesis, with zero runtime dependency on Google Colab.
    """

    def __init__(self) -> None:
        super().__init__(mode="mock")

    def health(self) -> ApiHealthResponse:
        active_upload = corpus_manager.get_active_corpus()
        corpus_desc = (
            f"Uploaded PDF ({active_upload['filename']} · {active_upload['leafSections']} sections)"
            if active_upload is not None
            else "777 Boundary-Reconstructed D2L Sections"
        )
        return ApiHealthResponse(
            status="ok",
            service="STAIR Live Server (Hybrid RRF Engine · Self-Hosted)",
            mode="server",
            modelConnected=True,
            colabConfigured=False,
            colabStatus="not_applicable",
            precision="Hybrid BM25+RRF",
            message=f"Direct live server retrieval active over {corpus_desc} (no Colab dependency).",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        started = time.perf_counter()
        active_upload = corpus_manager.get_active_corpus()
        retriever, _ = corpus_manager.get_active_hybrid_and_flat_indices()
        hits = retriever.search(request.question, top_k=1)
        elapsed_ms = max(1, int((time.perf_counter() - started) * 1000))

        if not hits:
            return RetrievalResult(
                isDemo=False,
                mode="server",
                resolutionStatus="failed",
                demoNotice="LIVE SERVER MODE: No matching section was found in the active index.",
                question=request.question,
                predictedSection=None,
                sectionId=None,
                sectionAlias=None,
                chapter=None,
                hierarchyPath=[],
                pdfPage=None,
                retrievedContent=None,
                groundedAnswer=None,
                predictionStatus="No Matching Section",
                fallbackUsed=False,
                latencyMs=elapsed_ms,
                confidence=None,
                matchScoreLabel="STAIR Live Server",
                error="No section matched the query.",
            )

        top = hits[0]
        page_str = (
            f"pp. {top.page}–{top.end_page}" if top.end_page > top.page else f"p. {top.page}"
        )
        content_obj = mock_data.load_section_content_by_id(top.section_id)
        full_text = (
            (content_obj or {}).get("normalizedText")
            or (content_obj or {}).get("reconstructedText")
            or (content_obj or {}).get("originalText")
            or top.snippet
        )
        grounded = _build_grounded_answer(
            question=request.question,
            content=full_text,
            section_title=top.title,
            chapter_title=top.chapter_title,
            page=top.page,
            end_page=top.end_page,
            section_id=top.section_id,
        )
        corpus_tag = (
            f"Uploaded PDF ({active_upload['filename']})"
            if active_upload is not None
            else "777 Reconstructed Sections"
        )
        return RetrievalResult(
            isDemo=False,
            mode="server",
            resolutionStatus="resolved",
            demoNotice=(
                f"LIVE SERVER RETRIEVAL: Answered directly by STAIR Hybrid RRF Engine over {corpus_tag} (no Colab needed)."
            ),
            question=request.question,
            predictedSection=top.title,
            sectionId=top.section_id,
            sectionAlias=top.alias or None,
            chapter=top.chapter_title,
            hierarchyPath=top.hierarchy_path,
            pdfPage=page_str,
            retrievedContent=full_text[:2500],
            groundedAnswer=grounded,
            predictionStatus="Live Server Hybrid Retrieval",
            fallbackUsed=False,
            latencyMs=elapsed_ms,
            confidence=None,
            matchScoreLabel=f"STAIR Hybrid RRF ({top.rrf_score:.4f} · BM25 {top.bm25_score:.2f})",
            error=None,
        )


def get_stair_service(mode_override: str | None = None) -> StairServiceProtocol:
    settings = get_backend_settings()
    active_mode = (mode_override or settings.service_mode).strip().lower()

    if active_mode == "live":
        return LiveColabStairService(settings=settings)
    if active_mode == "demo":
        return MockStairService(mode="demo")
    if active_mode == "mock":
        return MockStairService(mode="mock")
    return LiveHybridServerService()
