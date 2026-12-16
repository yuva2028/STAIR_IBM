"""FastAPI REST endpoints for STAIR dashboard."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.schemas import (
    ApiHealthResponse,
    CompareRetrievalPayload,
    CorpusResetPayload,
    DataQualityPayload,
    EvaluationPayload,
    KnowledgeDataset,
    PdfUploadPayload,
    ProjectStatsPayload,
    RetrievalRequest,
    RetrievalResult,
    SectionContentPayload,
)
from app.services.stair_service import ColabConnectionError, get_stair_service

router = APIRouter(prefix="/api", tags=["STAIR API"])


@router.get("/health", response_model=ApiHealthResponse)
def get_health(
    mode: Optional[Literal["server", "demo", "mock", "live"]] = Query(default=None),
) -> ApiHealthResponse:
    service = get_stair_service(mode_override=mode)
    return service.health()


@router.get("/project/stats", response_model=ProjectStatsPayload)
def get_project_stats() -> ProjectStatsPayload:
    return get_stair_service().get_project_stats()


@router.post("/retrieve", response_model=RetrievalResult)
def retrieve_section(payload: RetrievalRequest) -> RetrievalResult:
    service = get_stair_service(mode_override=payload.mode)
    try:
        return service.retrieve(payload)
    except ColabConnectionError as err:
        raise HTTPException(
            status_code=err.status_code,
            detail={"error": "colab_disconnected", "message": str(err)},
        ) from err


@router.post("/compare", response_model=CompareRetrievalPayload)
def compare_retrieval(payload: RetrievalRequest) -> CompareRetrievalPayload:
    service = get_stair_service(mode_override=payload.mode)
    try:
        return service.compare_with_bm25(payload)
    except ColabConnectionError as err:
        raise HTTPException(
            status_code=err.status_code,
            detail={"error": "colab_disconnected", "message": str(err)},
        ) from err


@router.get("/sections", response_model=KnowledgeDataset)
def get_sections() -> KnowledgeDataset:
    return get_stair_service().get_sections()


@router.get("/sections/{section_id}", response_model=SectionContentPayload)
def get_section_content(section_id: str) -> SectionContentPayload:
    content = get_stair_service().get_section_content(section_id)
    if content is None:
        raise HTTPException(status_code=404, detail=f"Section '{section_id}' not found.")
    return content


@router.get("/evaluation", response_model=EvaluationPayload)
def get_evaluation() -> EvaluationPayload:
    return get_stair_service().get_evaluation()


@router.get("/data-quality", response_model=DataQualityPayload)
def get_data_quality() -> DataQualityPayload:
    return get_stair_service().get_data_quality()


@router.post("/upload-pdf", response_model=PdfUploadPayload)
async def upload_pdf_corpus(file: UploadFile = File(...)) -> PdfUploadPayload:
    pdf_bytes = await file.read()
    try:
        return get_stair_service().upload_pdf(pdf_bytes=pdf_bytes, filename=file.filename or "uploaded.pdf")
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@router.post("/reset-corpus", response_model=CorpusResetPayload)
def reset_pdf_corpus() -> CorpusResetPayload:
    return get_stair_service().reset_corpus()
