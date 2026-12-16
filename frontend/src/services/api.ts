import { DATA_QUALITY_DATA } from '../data/dataQualityData';
import { EVALUATION_DATA } from '../data/evaluationData';
import {
  loadCompleteHierarchyDataset,
  parseAndValidateHierarchyJson,
  SAMPLE_KNOWLEDGE_DATA,
} from '../data/knowledgeData';
import { PROJECT_STATS_DATA } from '../data/projectData';
import { simulateDemoRetrieval } from '../data/retrievalDemoData';
import type {
  ApiHealthResponse,
  AppSettings,
  BM25BaselineHit,
  CompareRetrievalPayload,
  CorpusResetPayload,
  DataQualityPayload,
  EvaluationPayload,
  HierarchyNode,
  KnowledgeDataset,
  PdfUploadPayload,
  ProjectStatsPayload,
  RetrievalRequest,
  RetrievalResult,
  SectionContentPayload,
} from '../types/stair';

const DEFAULT_TIMEOUT_MS = 10000;
const INFERENCE_TIMEOUT_MS = 50000;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function buildUrl(baseUrl: string, path: string): string {
  const cleanBase = baseUrl.trim().replace(/\/+$/, '');
  return cleanBase ? `${cleanBase}${path}` : path;
}

function extractErrorMessage(rawText: string, status: number, statusText: string): string {
  if (!rawText) return `API ${status} ${statusText}`;
  try {
    const parsed = JSON.parse(rawText) as {
      detail?: string | { message?: string; error?: string };
      message?: string;
    };
    if (typeof parsed.detail === 'string') return parsed.detail;
    if (parsed.detail && typeof parsed.detail === 'object' && parsed.detail.message) {
      return parsed.detail.message;
    }
    if (parsed.message) return parsed.message;
  } catch {
    // Non-JSON error response
  }
  return `API ${status} ${statusText}: ${rawText.slice(0, 200)}`;
}

async function requestJson<T>(
  url: string,
  init?: RequestInit,
  timeoutMs: number = DEFAULT_TIMEOUT_MS
): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => '');
      throw new Error(extractErrorMessage(errorText, response.status, response.statusText));
    }

    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s while waiting for FastAPI / Colab runtime.`
      );
    }
    throw err instanceof Error ? err : new Error('Unexpected network error');
  } finally {
    clearTimeout(timeout);
  }
}

export const stairApi = {
  async checkHealth(settings: AppSettings): Promise<ApiHealthResponse> {
    if (settings.apiMode === 'demo') {
      return {
        status: 'ok',
        service: 'STAIR V3 Browser Demo Provider',
        mode: 'demo',
        modelConnected: false,
        colabConfigured: false,
        colabStatus: 'not_applicable',
        message:
          'Running in browser DEMONSTRATION mode. Trained Qwen2.5-0.5B LoRA model is not connected.',
        timestamp: new Date().toISOString(),
      };
    }

    const modeQuery = settings.apiMode;
    return requestJson<ApiHealthResponse>(
      buildUrl(settings.backendBaseUrl, `/api/health?mode=${modeQuery}`)
    );
  },

  async fetchProjectStats(settings: AppSettings): Promise<ProjectStatsPayload> {
    if (settings.apiMode === 'demo') {
      if (settings.simulateLatency) await sleep(200);
      return PROJECT_STATS_DATA;
    }

    return requestJson<ProjectStatsPayload>(
      buildUrl(settings.backendBaseUrl, '/api/project/stats')
    );
  },

  async retrieveSection(
    payload: RetrievalRequest,
    settings: AppSettings
  ): Promise<RetrievalResult> {
    if (!payload.question.trim()) {
      throw new Error('Please enter a question before running retrieval.');
    }

    if (settings.apiMode === 'demo') {
      if (settings.simulateLatency) {
        await sleep(650);
      }
      const res = simulateDemoRetrieval(payload.question);
      if (res.resolutionStatus === 'resolved' && res.retrievedContent && !res.groundedAnswer) {
        res.groundedAnswer = {
          answer: res.retrievedContent,
          citation: `${res.chapter ?? 'Dive into Deep Learning'} › ${res.predictedSection ?? 'Section'} (${res.pdfPage ?? 'n.p.'})`,
          sourceSectionId: res.sectionId,
          sourceTitle: res.predictedSection ?? 'Section',
          generationMode: 'demo-extractive',
          faithfulnessProxy: 1.0,
        };
      }
      return res;
    }

    const body: RetrievalRequest = {
      ...payload,
      mode: settings.apiMode,
    };

    return requestJson<RetrievalResult>(
      buildUrl(settings.backendBaseUrl, '/api/retrieve'),
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
      settings.apiMode === 'live' || settings.apiMode === 'server'
        ? INFERENCE_TIMEOUT_MS
        : DEFAULT_TIMEOUT_MS
    );
  },

  async fetchSections(settings: AppSettings): Promise<KnowledgeDataset> {
    if (settings.apiMode === 'demo') {
      if (settings.simulateLatency) await sleep(180);
      const { dataset } = await loadCompleteHierarchyDataset();
      return dataset;
    }

    const remote = await requestJson<unknown>(
      buildUrl(settings.backendBaseUrl, '/api/sections')
    );
    return parseAndValidateHierarchyJson(remote);
  },

  getFallbackSampleSections(): KnowledgeDataset {
    return SAMPLE_KNOWLEDGE_DATA;
  },

  async fetchEvaluation(settings: AppSettings): Promise<EvaluationPayload> {
    if (settings.apiMode === 'demo') {
      if (settings.simulateLatency) await sleep(180);
      return EVALUATION_DATA;
    }

    return requestJson<EvaluationPayload>(
      buildUrl(settings.backendBaseUrl, '/api/evaluation')
    );
  },

  async fetchDataQuality(settings: AppSettings): Promise<DataQualityPayload> {
    if (settings.apiMode === 'demo') {
      if (settings.simulateLatency) await sleep(180);
      return DATA_QUALITY_DATA;
    }

    return requestJson<DataQualityPayload>(
      buildUrl(settings.backendBaseUrl, '/api/data-quality')
    );
  },

  async fetchSectionContent(
    sectionId: string,
    settings: AppSettings
  ): Promise<SectionContentPayload | null> {
    if (settings.apiMode === 'demo') {
      const dq = DATA_QUALITY_DATA.sections.find((s) => s.sectionId === sectionId);
      if (!dq) return null;
      const [pStartRaw, pEndRaw] = dq.pages.split('–');
      const pStart = parseInt(pStartRaw, 10) || 1;
      const pEnd = parseInt(pEndRaw ?? pStartRaw, 10) || pStart;
      return {
        sectionId: dq.sectionId,
        title: dq.sectionTitle,
        alias: dq.alias,
        chapterTitle: dq.chapter,
        hierarchyPath: [dq.chapter, dq.sectionTitle],
        page: pStart,
        endPage: pEnd,
        originalText: dq.originalText,
        reconstructedText: dq.reconstructedText,
        normalizedText: dq.reconstructedText,
        originalCharCount: dq.originalCharCount,
        reconstructedCharCount: dq.reconstructedCharCount,
        removedChars: dq.removedSiblingChars,
        reconstructionStatus: dq.status,
      };
    }

    return requestJson<SectionContentPayload>(
      buildUrl(settings.backendBaseUrl, `/api/sections/${encodeURIComponent(sectionId)}`)
    );
  },

  async compareWithBm25(
    payload: RetrievalRequest,
    settings: AppSettings
  ): Promise<CompareRetrievalPayload> {
    if (settings.apiMode === 'demo') {
      const stairResult = await this.retrieveSection(payload, settings);
      const { dataset } = await loadCompleteHierarchyDataset();
      const leaves: HierarchyNode[] = [];
      const walk = (nodes: HierarchyNode[]) => {
        for (const n of nodes) {
          if (n.isLeaf && n.sectionId) leaves.push(n);
          if (n.children.length > 0) walk(n.children);
        }
      };
      walk(dataset.children);

      const qTokens = new Set(
        payload.question
          .toLowerCase()
          .split(/[^a-z0-9]+/)
          .filter((t) => t.length >= 3)
      );

      const scored: BM25BaselineHit[] = leaves
        .map((leaf) => {
          const titleTokens = leaf.title.toLowerCase().split(/[^a-z0-9]+/);
          const pathTokens = leaf.hierarchyPath.join(' ').toLowerCase().split(/[^a-z0-9]+/);
          let score = 0;
          for (const t of titleTokens) if (qTokens.has(t)) score += 3;
          for (const t of pathTokens) if (qTokens.has(t)) score += 1;
          return {
            sectionId: leaf.sectionId!,
            alias: leaf.alias,
            title: leaf.title,
            chapterTitle: leaf.chapterTitle,
            page: leaf.page ?? 1,
            endPage: leaf.endPage ?? leaf.page ?? 1,
            bm25Score: score,
            snippet: `${leaf.hierarchyPath.join(' › ')} (Browser ToC-token baseline)`,
          };
        })
        .filter((h) => h.bm25Score > 0)
        .sort((a, b) => b.bm25Score - a.bm25Score)
        .slice(0, 3);

      const flatRagDemoHits = scored.map((h, i) => ({
        chunkId: `demo-chunk-${i + 1}`,
        sectionId: h.sectionId,
        title: h.title,
        chapterTitle: h.chapterTitle,
        page: h.page,
        endPage: h.endPage,
        similarityScore: Number(Math.min(0.95, 0.45 + h.bm25Score * 0.05).toFixed(3)),
        snippet: `${h.snippet} · Switch to Mock Backend for real all-MiniLM-L6-v2 chunk similarity`,
      }));

      return {
        question: payload.question,
        stairResult,
        bm25TopHit: scored[0] ?? null,
        bm25Candidates: scored,
        flatRagTopHit: flatRagDemoHits[0] ?? null,
        flatRagCandidates: flatRagDemoHits,
      };
    }

    return requestJson<CompareRetrievalPayload>(
      buildUrl(settings.backendBaseUrl, '/api/compare'),
      {
        method: 'POST',
        body: JSON.stringify({ ...payload, mode: settings.apiMode }),
      },
      settings.apiMode === 'live' || settings.apiMode === 'server'
        ? INFERENCE_TIMEOUT_MS
        : DEFAULT_TIMEOUT_MS
    );
  },

  async uploadPdf(file: File, settings: AppSettings): Promise<PdfUploadPayload> {
    if (settings.apiMode === 'demo') {
      throw new Error(
        'PDF upload and extraction requires the FastAPI backend. Switch API Mode in Settings to Mock Backend or Live Colab.'
      );
    }
    const formData = new FormData();
    formData.append('file', file);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), INFERENCE_TIMEOUT_MS);
    try {
      const response = await fetch(buildUrl(settings.backendBaseUrl, '/api/upload-pdf'), {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });
      if (!response.ok) {
        const errorText = await response.text().catch(() => '');
        throw new Error(extractErrorMessage(errorText, response.status, response.statusText));
      }
      return (await response.json()) as PdfUploadPayload;
    } finally {
      clearTimeout(timeout);
    }
  },

  async resetCorpus(settings: AppSettings): Promise<CorpusResetPayload> {
    if (settings.apiMode === 'demo') {
      const { dataset } = await loadCompleteHierarchyDataset();
      return {
        status: 'ok',
        message: 'Restored Dive into Deep Learning hierarchy (Demo mode).',
        dataset,
      };
    }
    return requestJson<CorpusResetPayload>(
      buildUrl(settings.backendBaseUrl, '/api/reset-corpus'),
      { method: 'POST' },
      DEFAULT_TIMEOUT_MS
    );
  },
};
