"""Pydantic schemas matching the STAIR V3 TypeScript dashboard contracts."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class ApiHealthResponse(BaseModel):
    status: Literal["ok", "offline"]
    service: str
    mode: Literal["server", "demo", "mock", "live"]
    modelConnected: bool
    colabConfigured: bool = False
    colabStatus: Literal["online", "offline", "unconfigured", "not_applicable"] = "not_applicable"
    precision: Optional[str] = None
    message: str
    timestamp: str


class ProjectStat(BaseModel):
    id: str
    label: str
    value: str
    numericValue: Optional[int] = None
    sublabel: str
    accent: Literal["purple", "blue", "cyan", "emerald", "amber"]


class ModelConfigInfo(BaseModel):
    model: str
    fineTuning: str
    rank: int
    alpha: int
    trainingStatus: Literal["Completed", "In Progress", "Pending"]
    epochs: int
    learningRate: str
    maxSeqLength: int
    targetFormat: str
    checkpointPath: str


class ArchitectureStage(BaseModel):
    id: str
    step: int
    label: str
    shortTag: str
    description: str
    artifact: str
    metricBadge: str


class DatasetSplitStat(BaseModel):
    split: str
    count: int
    share: str
    color: str


class ActivityItem(BaseModel):
    id: str
    title: str
    detail: str
    timestamp: str
    status: Literal["completed", "warning", "investigating", "validated"]
    targetPage: str


class ProjectCompletionMilestone(BaseModel):
    id: str
    label: str
    detail: str
    status: Literal["completed", "in_progress", "pending"]
    percent: int


class ProjectStatsPayload(BaseModel):
    isDemo: bool
    stats: list[ProjectStat]
    modelInfo: ModelConfigInfo
    architecturePipeline: list[ArchitectureStage]
    datasetSplits: list[DatasetSplitStat]
    recentActivity: list[ActivityItem]
    completionMilestones: Optional[list[ProjectCompletionMilestone]] = None


class RetrievalRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural language textbook query")
    mode: Optional[Literal["server", "demo", "mock", "live"]] = None
    topK: Optional[int] = Field(default=1, ge=1, le=5)


class GroundedAnswerPayload(BaseModel):
    answer: str
    citation: str
    sourceSectionId: Optional[str] = None
    sourceTitle: str
    generationMode: str
    faithfulnessProxy: float


class RetrievalResult(BaseModel):
    isDemo: bool
    mode: Literal["server", "demo", "mock", "live"]
    resolutionStatus: Literal["resolved", "failed"] = "resolved"
    demoNotice: str
    question: str
    predictedSection: Optional[str] = None
    sectionId: Optional[str] = None
    sectionAlias: Optional[str] = None
    chapter: Optional[str] = None
    hierarchyPath: list[str] = Field(default_factory=list)
    pdfPage: Optional[str] = None
    retrievedContent: Optional[str] = None
    groundedAnswer: Optional[GroundedAnswerPayload] = None
    rawModelOutput: Optional[str] = None
    predictionStatus: str
    fallbackUsed: bool = False
    latencyMs: int
    confidence: Optional[float] = None
    matchScoreLabel: Optional[str] = None
    error: Optional[str] = None


class HierarchyNode(BaseModel):
    treeKey: str
    sectionId: Optional[str] = None
    title: str
    level: int
    page: Optional[int] = None
    endPage: Optional[int] = None
    parentTitle: Optional[str] = None
    chapterTitle: str
    isLeaf: bool
    alias: Optional[str] = None
    charCount: Optional[int] = None
    hierarchyPath: list[str]
    children: list["HierarchyNode"] = Field(default_factory=list)


HierarchyNode.model_rebuild()


class KnowledgeDataset(BaseModel):
    title: str
    totalBookPages: int
    totalNodes: int
    leafSections: int
    isSample: bool
    isDemo: Optional[bool] = True
    sourceLabel: Optional[str] = None
    validationStatus: Optional[Literal["Validated", "Fallback Sample"]] = None
    children: list[HierarchyNode]


class ModelEvalRow(BaseModel):
    modelKey: Literal["fine-tuned", "zero-shot"]
    label: str
    recallAt1: Optional[float] = None
    validLeafRate: float
    sectionAccuracy: Optional[float] = None
    rawCorrect: int
    endToEndCorrect: int
    totalTestSamples: int
    fallbackRate: Optional[float] = None
    meanLatencySeconds: Optional[float] = None


class LocalAblationRow(BaseModel):
    method: str
    top1Pct: float
    top5Pct: float
    top20Pct: float
    note: str


class V4AblationBlock(BaseModel):
    datasetLabel: str
    totalQuestions: int
    rows: list[LocalAblationRow]


class V4CheckpointPoint(BaseModel):
    evaluated: int
    recallAt1Pct: float
    validLeafPct: float


class V4EvalSummary(BaseModel):
    modelLabel: str
    testSamples: int
    recallAt1Pct: float
    validLeafRatePct: float
    rawCorrect: int
    bm25Top1AccuracyPct: float
    meanLatencySeconds: float
    progression: list[V4CheckpointPoint]


class FlatRagMetricsPayload(BaseModel):
    totalChunks: int
    pageHitAt1Pct: float
    pageHitAt5Pct: float
    meanFaithfulnessProxy: float
    meanLatencyMs: float


class StairHybridMetricsPayload(BaseModel):
    sectionTop1Pct: float
    sectionTop5Pct: float
    sectionTop20Pct: float
    pageHitAt1Pct: float
    meanFaithfulnessProxy: float
    meanLatencyMs: float


class StairVsRagEvalPayload(BaseModel):
    totalQuestions: int
    embeddingBackend: str
    vectorIndexBackend: str
    flatRag: FlatRagMetricsPayload
    stairHybrid: StairHybridMetricsPayload


class EvaluationPayload(BaseModel):
    isDemo: bool
    testSampleCount: int
    warningBanner: str
    summaryPoints: list[str]
    fineTuned: ModelEvalRow
    zeroShot: ModelEvalRow
    v4Evaluation: Optional[V4EvalSummary] = None
    v4Ablation: Optional[V4AblationBlock] = None
    stairVsRagEval: Optional[StairVsRagEvalPayload] = None


class DataQualityStats(BaseModel):
    multiSectionPagesInvestigated: int
    identicalTextPages: int
    exactDuplicateGroups: int
    sectionsInDuplicateGroups: int
    totalLeafSections: int


class ReconstructionPipelineStep(BaseModel):
    id: str
    step: int
    label: str
    description: str
    detail: str


class SectionReconstructionItem(BaseModel):
    id: str
    sectionTitle: str
    sectionId: str
    alias: str
    chapter: str
    pages: str
    similarityPercent: Optional[float] = None
    status: Literal["Validated", "Not Yet Reconstructed"]
    duplicateGroupSize: int
    originalCharCount: int
    reconstructedCharCount: Optional[int] = None
    removedSiblingChars: Optional[int] = None
    removedSiblingSections: list[str]
    originalText: str
    reconstructedText: Optional[str] = None
    removedSiblingPreview: Optional[str] = None
    notes: str


class DataQualityPayload(BaseModel):
    isDemo: bool
    stats: DataQualityStats
    v4Audit: Optional[dict[str, object]] = None
    pipelineSteps: list[ReconstructionPipelineStep]
    sections: list[SectionReconstructionItem]


class SectionContentPayload(BaseModel):
    sectionId: str
    title: str
    alias: Optional[str] = None
    chapterTitle: str
    hierarchyPath: list[str]
    page: int
    endPage: int
    originalText: str
    reconstructedText: Optional[str] = None
    normalizedText: Optional[str] = None
    originalCharCount: int
    reconstructedCharCount: Optional[int] = None
    removedChars: Optional[int] = None
    reconstructionStatus: str


class BM25BaselineHit(BaseModel):
    sectionId: str
    alias: Optional[str] = None
    title: str
    chapterTitle: str
    page: int
    endPage: int
    bm25Score: float
    snippet: str


class FlatRagHit(BaseModel):
    chunkId: str
    sectionId: str
    title: str
    chapterTitle: str
    page: int
    endPage: int
    similarityScore: float
    snippet: str


class CompareRetrievalPayload(BaseModel):
    question: str
    stairResult: RetrievalResult
    bm25TopHit: Optional[BM25BaselineHit] = None
    bm25Candidates: list[BM25BaselineHit] = Field(default_factory=list)
    flatRagTopHit: Optional[FlatRagHit] = None
    flatRagCandidates: list[FlatRagHit] = Field(default_factory=list)


class PdfUploadPayload(BaseModel):
    status: str
    filename: str
    title: str
    totalPages: int
    totalNodes: int
    leafSections: int
    tocSource: str
    message: str
    dataset: KnowledgeDataset


class CorpusResetPayload(BaseModel):
    status: str
    message: str
    dataset: KnowledgeDataset
