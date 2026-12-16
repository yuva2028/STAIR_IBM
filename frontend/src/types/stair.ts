export type NavPageId =
  | 'overview'
  | 'playground'
  | 'explorer'
  | 'evaluation'
  | 'data-quality'
  | 'project-info'
  | 'settings';

export type ApiMode = 'server' | 'demo' | 'mock' | 'live';

export interface ProjectStat {
  id: string;
  label: string;
  value: string;
  numericValue?: number;
  sublabel: string;
  accent: 'purple' | 'blue' | 'cyan' | 'emerald' | 'amber';
}

export interface ModelConfigInfo {
  model: string;
  fineTuning: string;
  rank: number;
  alpha: number;
  trainingStatus: 'Completed' | 'In Progress' | 'Pending';
  epochs: number;
  learningRate: string;
  maxSeqLength: number;
  targetFormat: string;
  checkpointPath: string;
}

export interface ArchitectureStage {
  id: string;
  step: number;
  label: string;
  shortTag: string;
  description: string;
  artifact: string;
  metricBadge: string;
  targetPage?: NavPageId;
}

export interface ActivityItem {
  id: string;
  title: string;
  detail: string;
  timestamp: string;
  status: 'completed' | 'warning' | 'investigating' | 'validated';
  targetPage: NavPageId;
}

export interface DatasetSplitStat {
  split: string;
  count: number;
  share: string;
  color: string;
}

export interface ProjectCompletionMilestone {
  id: string;
  label: string;
  detail: string;
  status: 'completed' | 'in_progress' | 'pending';
  percent: number;
}

export interface ProjectStatsPayload {
  isDemo: boolean;
  stats: ProjectStat[];
  modelInfo: ModelConfigInfo;
  architecturePipeline: ArchitectureStage[];
  datasetSplits: DatasetSplitStat[];
  recentActivity: ActivityItem[];
  completionMilestones?: ProjectCompletionMilestone[];
}

export interface ExampleQuestion {
  id: string;
  question: string;
  topic: string;
  expectedAlias: string;
  expectedSection: string;
}

export interface RetrievalRequest {
  question: string;
  mode?: ApiMode;
  topK?: number;
}

export interface GroundedAnswerPayload {
  answer: string;
  citation: string;
  sourceSectionId?: string | null;
  sourceTitle: string;
  generationMode: string;
  faithfulnessProxy: number;
}

export interface RetrievalResult {
  isDemo: boolean;
  mode: ApiMode;
  resolutionStatus: 'resolved' | 'failed';
  demoNotice: string;
  question: string;
  predictedSection: string | null;
  sectionId: string | null;
  sectionAlias: string | null;
  chapter: string | null;
  hierarchyPath: string[];
  pdfPage: string | null;
  retrievedContent: string | null;
  groundedAnswer?: GroundedAnswerPayload | null;
  rawModelOutput?: string | null;
  predictionStatus: string;
  fallbackUsed: boolean;
  latencyMs: number;
  confidence?: number | null;
  matchScoreLabel?: string;
  error?: string | null;
}

export interface QuestionHistoryItem {
  id: string;
  question: string;
  predictedSection: string;
  sectionAlias: string;
  chapter: string;
  pdfPage: string;
  isDemo: boolean;
  mode: ApiMode;
  fallbackUsed: boolean;
  timestamp: string;
  result: RetrievalResult;
}

export interface HierarchyNode {
  treeKey: string;
  sectionId: string | null;
  title: string;
  level: number;
  page: number | null;
  endPage: number | null;
  parentTitle: string | null;
  chapterTitle: string;
  isLeaf: boolean;
  alias: string | null;
  charCount: number | null;
  hierarchyPath: string[];
  children: HierarchyNode[];
}

export interface KnowledgeDataset {
  title: string;
  totalBookPages: number;
  totalNodes: number;
  leafSections: number;
  isSample: boolean;
  isDemo?: boolean;
  sourceLabel?: string;
  validationStatus?: 'Validated' | 'Fallback Sample';
  children: HierarchyNode[];
}

export interface ModelEvalRow {
  modelKey: 'fine-tuned' | 'zero-shot';
  label: string;
  recallAt1: number | null;
  validLeafRate: number;
  sectionAccuracy: number | null;
  rawCorrect: number;
  endToEndCorrect: number;
  totalTestSamples: number;
  fallbackRate: number | null;
  meanLatencySeconds: number | null;
}

export interface LocalAblationRow {
  method: string;
  top1Pct: number;
  top5Pct: number;
  top20Pct: number;
  note: string;
}

export interface V4EvalSummary {
  modelLabel: string;
  testSamples: number;
  recallAt1Pct: number;
  validLeafRatePct: number;
  rawCorrect: number;
  bm25Top1AccuracyPct: number;
  meanLatencySeconds: number;
  progression: { evaluated: number; recallAt1Pct: number; validLeafPct: number }[];
}

export interface FlatRagMetricsPayload {
  totalChunks: number;
  pageHitAt1Pct: number;
  pageHitAt5Pct: number;
  meanFaithfulnessProxy: number;
  meanLatencyMs: number;
}

export interface StairHybridMetricsPayload {
  sectionTop1Pct: number;
  sectionTop5Pct: number;
  sectionTop20Pct: number;
  pageHitAt1Pct: number;
  meanFaithfulnessProxy: number;
  meanLatencyMs: number;
}

export interface StairVsRagEvalPayload {
  totalQuestions: number;
  embeddingBackend: string;
  vectorIndexBackend: string;
  flatRag: FlatRagMetricsPayload;
  stairHybrid: StairHybridMetricsPayload;
}

export interface EvaluationPayload {
  isDemo: boolean;
  testSampleCount: number;
  warningBanner: string;
  summaryPoints: string[];
  fineTuned: ModelEvalRow;
  zeroShot: ModelEvalRow;
  v4Evaluation?: V4EvalSummary;
  v4Ablation?: {
    datasetLabel: string;
    totalQuestions: number;
    rows: LocalAblationRow[];
  };
  stairVsRagEval?: StairVsRagEvalPayload;
}

export interface DataQualityStats {
  multiSectionPagesInvestigated: number;
  identicalTextPages: number;
  exactDuplicateGroups: number;
  sectionsInDuplicateGroups: number;
  totalLeafSections: number;
}

export interface ReconstructionPipelineStep {
  id: string;
  step: number;
  label: string;
  description: string;
  detail: string;
}

export interface SectionReconstructionItem {
  id: string;
  sectionTitle: string;
  sectionId: string;
  alias: string;
  chapter: string;
  pages: string;
  similarityPercent: number | null;
  status: 'Validated' | 'Not Yet Reconstructed';
  duplicateGroupSize: number;
  originalCharCount: number;
  reconstructedCharCount: number | null;
  removedSiblingChars: number | null;
  removedSiblingSections: string[];
  originalText: string;
  reconstructedText: string | null;
  removedSiblingPreview: string | null;
  notes: string;
}

export interface DataQualityV4Audit {
  total_sections: number;
  sections_trimmed: number;
  leading_trims: number;
  trailing_trims: number;
  before_duplicate_groups: number;
  before_sections_in_duplicates: number;
  after_duplicate_groups: number;
  after_sections_in_duplicates: number;
  total_chars_before: number;
  total_chars_after: number;
  total_sibling_chars_removed: number;
}

export interface DataQualityPayload {
  isDemo: boolean;
  stats: DataQualityStats;
  v4Audit?: DataQualityV4Audit | null;
  pipelineSteps: ReconstructionPipelineStep[];
  sections: SectionReconstructionItem[];
}

export interface SectionContentPayload {
  sectionId: string;
  title: string;
  alias: string | null;
  chapterTitle: string;
  hierarchyPath: string[];
  page: number;
  endPage: number;
  originalText: string;
  reconstructedText: string | null;
  normalizedText: string | null;
  originalCharCount: number;
  reconstructedCharCount: number | null;
  removedChars: number | null;
  reconstructionStatus: string;
}

export interface BM25BaselineHit {
  sectionId: string;
  alias: string | null;
  title: string;
  chapterTitle: string;
  page: number;
  endPage: number;
  bm25Score: number;
  snippet: string;
}

export interface FlatRagHit {
  chunkId: string;
  sectionId: string;
  title: string;
  chapterTitle: string;
  page: number;
  endPage: number;
  similarityScore: number;
  snippet: string;
}

export interface CompareRetrievalPayload {
  question: string;
  stairResult: RetrievalResult;
  bm25TopHit: BM25BaselineHit | null;
  bm25Candidates: BM25BaselineHit[];
  flatRagTopHit?: FlatRagHit | null;
  flatRagCandidates?: FlatRagHit[];
}

export interface PdfUploadPayload {
  status: string;
  filename: string;
  title: string;
  totalPages: number;
  totalNodes: number;
  leafSections: number;
  tocSource: string;
  message: string;
  dataset: KnowledgeDataset;
}

export interface CorpusResetPayload {
  status: string;
  message: string;
  dataset: KnowledgeDataset;
}

export interface ProjectInfoData {
  project: string;
  fullName: string;
  book: string;
  bookAuthors: string;
  baseModel: string;
  fineTuning: string;
  loraRank: number;
  loraAlpha: number;
  framework: string;
  environment: string;
  compute: string;
  storage: string;
  objectives: string[];
  limitations: string[];
  futureWork: string[];
}

export interface ApiHealthResponse {
  status: 'ok' | 'offline';
  service: string;
  mode: ApiMode;
  modelConnected: boolean;
  colabConfigured?: boolean;
  colabStatus?: 'online' | 'offline' | 'unconfigured' | 'not_applicable';
  precision?: string | null;
  message: string;
  timestamp: string;
}

export interface AppSettings {
  apiMode: ApiMode;
  backendBaseUrl: string;
  showAliases: boolean;
  simulateLatency: boolean;
  showDemoWatermarks: boolean;
}
