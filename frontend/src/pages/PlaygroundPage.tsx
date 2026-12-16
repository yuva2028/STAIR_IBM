import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  CornerDownLeft,
  FileText,
  History,
  Layers,
  Radio,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
  Tag,
  Terminal,
  Trash2,
} from 'lucide-react';
import { DemoBadge } from '../components/ui/DemoBadge';
import { GlassCard } from '../components/ui/GlassCard';
import { ErrorState } from '../components/ui/StateViews';
import { useSettings } from '../context/SettingsContext';
import { EXAMPLE_QUESTIONS } from '../data/retrievalDemoData';
import { stairApi } from '../services/api';
import type {
  ApiHealthResponse,
  BM25BaselineHit,
  FlatRagHit,
  NavPageId,
  QuestionHistoryItem,
  RetrievalResult,
} from '../types/stair';

interface PlaygroundPageProps {
  onNavigate: (page: NavPageId, queryContext?: string) => void;
  autoQuery?: { question: string; seq: number };
}

const HISTORY_STORAGE_KEY = 'stair_v5_playground_history';

const PIPELINE_TRACE = [
  'Building Hybrid BM25 + Dense RRF section shortlist',
  'Scoring ToC leaf candidates across full corpus',
  'Resolving exact section span & page citation',
  'Synthesizing grounded answer directly from source',
];

export function PlaygroundPage({ onNavigate, autoQuery }: PlaygroundPageProps) {
  const { settings, updateSettings } = useSettings();
  const [question, setQuestion] = useState(autoQuery?.question ?? '');
  const lastAutoSeqRef = useRef<number>(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RetrievalResult | null>(null);
  const [health, setHealth] = useState<ApiHealthResponse | null>(null);
  const [activeCorpusLabel, setActiveCorpusLabel] = useState<string | null>(null);
  const [healthChecking, setHealthChecking] = useState(false);
  const [copied, setCopied] = useState(false);
  const [copiedCite, setCopiedCite] = useState(false);
  const [compareBm25, setCompareBm25] = useState(true);
  const [bm25Hits, setBm25Hits] = useState<BM25BaselineHit[]>([]);
  const [flatRagHits, setFlatRagHits] = useState<FlatRagHit[]>([]);

  useEffect(() => {
    if (autoQuery && autoQuery.question.trim() && autoQuery.seq !== lastAutoSeqRef.current) {
      lastAutoSeqRef.current = autoQuery.seq;
      setQuestion(autoQuery.question);
      void runRetrieval(autoQuery.question);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoQuery]);
  const [history, setHistory] = useState<QuestionHistoryItem[]>(() => {
    try {
      const raw = localStorage.getItem(HISTORY_STORAGE_KEY);
      return raw ? (JSON.parse(raw) as QuestionHistoryItem[]) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(history));
    } catch {
      // Ignore storage errors
    }
  }, [history]);

  const refreshHealth = async () => {
    setHealthChecking(true);
    try {
      const res = await stairApi.checkHealth(settings);
      setHealth(res);
    } catch (err) {
      setHealth({
        status: 'offline',
        service: 'FastAPI Backend Unreachable',
        mode: settings.apiMode,
        modelConnected: false,
        colabStatus: 'offline',
        message: err instanceof Error ? err.message : 'Unable to reach FastAPI backend.',
        timestamp: new Date().toISOString(),
      });
    } finally {
      setHealthChecking(false);
    }
  };

  useEffect(() => {
    void refreshHealth();
    void stairApi
      .fetchSections(settings)
      .then((ds) => {
        if (ds.sourceLabel?.startsWith('Uploaded PDF')) {
          setActiveCorpusLabel(`${ds.title} (${ds.leafSections} sections)`);
        } else {
          setActiveCorpusLabel(`${ds.title} · ${ds.totalNodes.toLocaleString()} ToC nodes`);
        }
      })
      .catch(() => setActiveCorpusLabel(null));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.apiMode, settings.backendBaseUrl]);

  const runRetrieval = async (queryText: string) => {
    const trimmed = queryText.trim();
    if (!trimmed) {
      setError('Please enter a textbook question or pick an example prompt below.');
      return;
    }

    setLoading(true);
    setError(null);
    setCopied(false);
    setBm25Hits([]);
    setFlatRagHits([]);
    try {
      let response: RetrievalResult;
      if (compareBm25) {
        const cmp = await stairApi.compareWithBm25({ question: trimmed }, settings);
        response = cmp.stairResult;
        setBm25Hits(cmp.bm25Candidates);
        setFlatRagHits(cmp.flatRagCandidates ?? []);
      } else {
        response = await stairApi.retrieveSection({ question: trimmed }, settings);
      }
      setResult(response);
      const entry: QuestionHistoryItem = {
        id: `hist_${Date.now()}`,
        question: trimmed,
        predictedSection:
          response.resolutionStatus === 'failed'
            ? 'Alias Resolution Failed'
            : response.predictedSection ?? 'Unknown Section',
        sectionAlias: response.sectionAlias ?? '—',
        chapter: response.chapter ?? '—',
        pdfPage: response.pdfPage ?? '—',
        isDemo: response.isDemo,
        mode: response.mode,
        fallbackUsed: response.fallbackUsed,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        result: response,
      };
      setHistory((prev) => [entry, ...prev.filter((h) => h.question !== trimmed)].slice(0, 12));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Retrieval request failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void runRetrieval(question);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      void runRetrieval(question);
    }
  };

  const handleExampleClick = (exampleQuestion: string) => {
    setQuestion(exampleQuestion);
    void runRetrieval(exampleQuestion);
  };

  const handleCopyResult = async () => {
    if (!result) return;
    const modeLabel =
      result.mode === 'server'
        ? 'LIVE SERVER MODE'
        : result.mode === 'live'
        ? 'LIVE COLAB MODE'
        : result.mode === 'mock'
        ? 'MOCK BACKEND MODE'
        : 'DEMO MODE';

    const lines = [
      `STAIR V3 Retrieval Output (${modeLabel})`,
      `Question: ${result.question}`,
      `Status: ${result.predictionStatus}`,
      ...(result.resolutionStatus === 'resolved'
        ? [
            `Predicted Section: ${result.predictedSection ?? '—'} (${result.sectionId ?? '—'})`,
            `Section Alias: ${result.sectionAlias ?? '—'}`,
            `Chapter: ${result.chapter ?? '—'}`,
            `Hierarchy Path: ${result.hierarchyPath.join(' > ')}`,
            `PDF Page: ${result.pdfPage ?? '—'}`,
            ...(typeof result.confidence === 'number'
              ? [`Confidence: ${(result.confidence * 100).toFixed(1)}%`]
              : []),
            `Retrieved Content:\n${result.retrievedContent ?? ''}`,
          ]
        : [
            `Attempted Alias: ${result.sectionAlias ?? 'None'}`,
            `Raw Model Output: ${result.rawModelOutput ?? ''}`,
            `Error: ${result.error ?? 'Alias resolution failed.'}`,
          ]),
    ];
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setError('Clipboard access was denied by the browser.');
    }
  };

  const handleCopyMarkdownCitation = async () => {
    if (!result || result.resolutionStatus !== 'resolved') return;
    const answerText = result.groundedAnswer?.answer ?? result.retrievedContent ?? '';
    const citationLine =
      result.groundedAnswer?.citation ??
      `${result.chapter ?? 'Textbook'} › ${result.predictedSection ?? 'Section'} (${result.pdfPage ?? 'n.p.'})`;
    const md = `> ${answerText.trim()}\n>\n> — **STAIR Citation:** ${citationLine} \`[${result.sectionAlias ?? 'N/A'}]\``;
    try {
      await navigator.clipboard.writeText(md);
      setCopiedCite(true);
      setTimeout(() => setCopiedCite(false), 2000);
    } catch {
      setError('Clipboard access was denied by the browser.');
    }
  };

  const handleClearHistory = () => {
    setHistory([]);
    try {
      localStorage.removeItem(HISTORY_STORAGE_KEY);
    } catch {
      // Ignore storage error
    }
  };

  const modeBadge =
    settings.apiMode === 'server'
      ? {
          label: 'LIVE SERVER MODE',
          cls: 'border-emerald-500/45 bg-emerald-500/15 text-emerald-300',
        }
      : settings.apiMode === 'live'
      ? {
          label: 'LIVE COLAB MODE',
          cls: 'border-[#22D3EE]/45 bg-[#22D3EE]/15 text-[#67E8F9]',
        }
      : settings.apiMode === 'mock'
      ? {
          label: 'MOCK BACKEND MODE',
          cls: 'border-[#8B5CF6]/45 bg-[#8B5CF6]/15 text-[#DDD6FE]',
        }
      : {
          label: 'DEMO MODE',
          cls: 'border-amber-400/45 bg-amber-400/15 text-amber-200',
        };

  return (
    <div className="space-y-6">
      {/* Header + Inline 3-Mode Selector & Active Corpus Indicator */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-extrabold tracking-tight text-[#F8FAFC] sm:text-3xl">
              Retrieval Playground
            </h1>
            {activeCorpusLabel && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#22D3EE]/35 bg-[#22D3EE]/10 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[#67E8F9]">
                <BookOpen className="h-3 w-3" />
                {activeCorpusLabel}
              </span>
            )}
          </div>
          <p className="mt-1.5 text-sm text-[#94A3B8]">
            Structure-aware hierarchical retrieval, 2-character alias resolution, and cited answer synthesis.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 self-start lg:self-auto">
          <div
            className="inline-flex items-center rounded-xl border border-white/[0.1] bg-[#0D1222]/90 p-1"
            role="group"
            aria-label="Quick operating mode switch"
          >
            {(['server', 'demo', 'mock', 'live'] as const).map((m) => {
              const active = settings.apiMode === m;
              return (
                <button
                  key={m}
                  type="button"
                  onClick={() => updateSettings({ apiMode: m })}
                  className={`cursor-pointer rounded-lg px-2.5 py-1 font-mono text-[11px] font-bold uppercase transition-all ${
                    active
                      ? m === 'server'
                        ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                        : m === 'live'
                        ? 'bg-[#22D3EE]/20 text-[#67E8F9] ring-1 ring-[#22D3EE]/40'
                        : m === 'mock'
                        ? 'bg-[#8B5CF6]/25 text-[#DDD6FE] ring-1 ring-[#8B5CF6]/45'
                        : 'bg-amber-400/20 text-amber-200 ring-1 ring-amber-400/40'
                      : 'text-[#94A3B8] hover:text-white'
                  }`}
                >
                  {m === 'live' ? 'colab' : m}
                </button>
              );
            })}
          </div>

          <div
            className={`hidden items-center gap-2 rounded-xl border px-3 py-1.5 text-[11px] font-bold tracking-wider uppercase sm:inline-flex ${modeBadge.cls}`}
          >
            <Radio className="h-3.5 w-3.5 animate-pulse" />
            <span>{modeBadge.label}</span>
          </div>

          <button
            type="button"
            disabled={healthChecking}
            onClick={() => void refreshHealth()}
            title="Check live server status"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2 text-xs font-semibold text-[#CBD5E1] transition-colors hover:bg-white/[0.08] disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${healthChecking ? 'animate-spin' : ''}`} />
            {health?.mode === 'server' && health?.modelConnected
              ? 'Server Online'
              : health?.modelConnected
              ? 'Colab Online'
              : 'Check Status'}
          </button>
        </div>
      </div>

      {/* Mode & Runtime Availability Disclaimer Banner */}
      <div
        className={`flex flex-col justify-between gap-3 rounded-2xl border p-4 sm:flex-row sm:items-center ${
          settings.apiMode === 'server'
            ? health?.status === 'ok'
              ? 'border-emerald-500/35 bg-emerald-500/[0.07]'
              : 'border-rose-500/35 bg-rose-500/[0.07]'
            : settings.apiMode === 'live'
            ? health?.modelConnected
              ? 'border-[#22D3EE]/35 bg-[#22D3EE]/[0.07]'
              : 'border-rose-500/35 bg-rose-500/[0.07]'
            : settings.apiMode === 'mock'
            ? 'border-[#8B5CF6]/35 bg-[#8B5CF6]/[0.07]'
            : 'border-amber-400/30 bg-amber-400/[0.07]'
        }`}
      >
        <div className="flex items-start gap-3">
          <AlertCircle
            className={`mt-0.5 h-5 w-5 shrink-0 ${
              settings.apiMode === 'server'
                ? health?.status === 'ok'
                  ? 'text-emerald-300'
                  : 'text-rose-300'
                : settings.apiMode === 'live'
                ? health?.modelConnected
                  ? 'text-[#22D3EE]'
                  : 'text-rose-300'
                : settings.apiMode === 'mock'
                ? 'text-[#C4B5FD]'
                : 'text-amber-300'
            }`}
          />
          <div className="text-xs leading-relaxed text-[#E2E8F0]">
            {settings.apiMode === 'server' && (
              <>
                <span
                  className={`font-bold ${
                    health?.status === 'ok' ? 'text-emerald-200' : 'text-rose-200'
                  }`}
                >
                  {health?.status === 'ok'
                    ? `LIVE SERVER MODE — Direct STAIR Hybrid Retrieval (${settings.backendBaseUrl}).`
                    : `LIVE SERVER MODE — Backend unreachable (${settings.backendBaseUrl}).`}
                </span>{' '}
                {health?.status === 'ok'
                  ? 'Queries run live across all 777 reconstructed sections (or uploaded PDF) directly on the deployed server — zero Google Colab needed.'
                  : health?.message ?? 'Check server URL in Settings or switch to Demo mode for offline preview.'}
              </>
            )}
            {settings.apiMode === 'demo' && (
              <>
                <span className="font-bold text-amber-200">
                  DEMO MODE — Trained Qwen2.5-0.5B LoRA model is not connected.
                </span>{' '}
                Predictions below come from browser demonstration data and are never presented as live model outputs.
              </>
            )}
            {settings.apiMode === 'mock' && (
              <>
                <span className="font-bold text-[#DDD6FE]">
                  MOCK BACKEND MODE — Connected to FastAPI mock provider ({settings.backendBaseUrl}).
                </span>{' '}
                Returns simulated server responses without invoking the Colab GPU runtime.
              </>
            )}
            {settings.apiMode === 'live' && (
              <>
                <span
                  className={`font-bold ${
                    health?.modelConnected ? 'text-emerald-200' : 'text-rose-200'
                  }`}
                >
                  {health?.modelConnected
                    ? `LIVE COLAB MODE — Connected to Qwen2.5-0.5B + LoRA (${health.precision ?? 'FP16'}).`
                    : 'LIVE COLAB MODE — Colab runtime or FastAPI backend is currently unavailable.'}
                </span>{' '}
                {health?.message}
              </>
            )}
          </div>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('settings')}
          className="shrink-0 cursor-pointer rounded-xl border border-white/15 bg-white/[0.06] px-3 py-1.5 text-xs font-semibold text-[#F8FAFC] transition-colors hover:bg-white/[0.12]"
        >
          Switch Mode
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left / Main Column: Query Input + Results */}
        <div className="space-y-6 xl:col-span-8">
          {/* Query Input Card */}
          <GlassCard className="p-6">
            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <div className="mb-2 flex items-center justify-between">
                  <label htmlFor="retrieval-question" className="text-sm font-semibold text-[#F8FAFC]">
                    Ask a Textbook Question
                  </label>
                  <span className="hidden items-center gap-1 font-mono text-[11px] text-[#94A3B8] sm:inline-flex">
                    <CornerDownLeft className="h-3 w-3" />
                    Ctrl + Enter to submit
                  </span>
                </div>
                <textarea
                  id="retrieval-question"
                  rows={4}
                  value={question}
                  onKeyDown={handleKeyDown}
                  onChange={(e) => {
                    setQuestion(e.target.value);
                    if (error) setError(null);
                  }}
                  placeholder="e.g., Explain gradient descent"
                  className="w-full resize-y rounded-2xl border border-white/[0.1] bg-[#0D1222]/90 p-4 text-sm leading-relaxed text-[#F8FAFC] placeholder-[#64748B] transition-colors focus:border-[#8B5CF6]/60 focus:outline-none sm:text-base"
                />
              </div>

              <div className="flex flex-col-reverse justify-between gap-3 sm:flex-row sm:items-center">
                <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-[#CBD5E1]">
                  <input
                    type="checkbox"
                    checked={compareBm25}
                    onChange={(e) => setCompareBm25(e.target.checked)}
                    className="h-3.5 w-3.5 accent-[#22D3EE]"
                  />
                  <span>Compare side-by-side with BM25 &amp; Flat Dense RAG</span>
                </label>
                <div className="flex items-center gap-2.5">
                  {question.trim().length > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        setQuestion('');
                        setError(null);
                      }}
                      className="cursor-pointer rounded-xl border border-white/10 bg-white/[0.04] px-4 py-2.5 text-xs font-semibold text-[#CBD5E1] transition-colors hover:bg-white/[0.08]"
                    >
                      Clear
                    </button>
                  )}
                  <button
                    type="submit"
                    disabled={loading}
                    className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#8B5CF6] to-[#3B82F6] px-5 py-2.5 text-sm font-semibold text-white shadow-glow-primary transition-opacity duration-200 hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    <Send className="h-4 w-4" />
                    {loading ? 'Running Retrieval...' : 'Retrieve Section'}
                  </button>
                </div>
              </div>
            </form>

            {/* Example Questions */}
            <div className="mt-6 border-t border-white/[0.07] pt-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-xs font-bold uppercase tracking-wider text-[#94A3B8]">
                  Example Questions
                </h2>
                <span className="font-mono text-[11px] text-[#64748B]">6 curated D2L prompts</span>
              </div>
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                {EXAMPLE_QUESTIONS.map((ex) => (
                  <button
                    key={ex.id}
                    type="button"
                    disabled={loading}
                    onClick={() => handleExampleClick(ex.question)}
                    className="group flex cursor-pointer flex-col justify-between rounded-xl border border-white/[0.08] bg-[#0D1222]/75 p-3.5 text-left transition-all duration-200 hover:border-[#8B5CF6]/45 hover:bg-white/[0.05] disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-[#22D3EE]">{ex.topic}</span>
                      <span className="rounded bg-[#8B5CF6]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#C4B5FD]">
                        {ex.expectedAlias}
                      </span>
                    </div>
                    <p className="mt-1.5 line-clamp-2 text-xs leading-relaxed text-[#CBD5E1] group-hover:text-white">
                      {ex.question}
                    </p>
                  </button>
                ))}
              </div>
            </div>
          </GlassCard>

          {/* Error / Disconnection State */}
          {error && (
            <ErrorState
              title={
                settings.apiMode === 'live'
                  ? 'Live Colab / Backend Connection Issue'
                  : 'Retrieval Failed'
              }
              message={error}
              onRetry={() => void runRetrieval(question)}
              onFallbackToDemo={
                settings.apiMode !== 'demo'
                  ? () => updateSettings({ apiMode: 'demo' })
                  : undefined
              }
            />
          )}

          {/* Search Loading Animation */}
          {loading && (
            <GlassCard className="p-6">
              <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-center gap-3.5">
                  <div className="relative h-11 w-11 shrink-0">
                    <div className="absolute inset-0 rounded-full border-2 border-[#8B5CF6]/20" />
                    <div className="absolute inset-0 animate-spin rounded-full border-2 border-transparent border-t-[#8B5CF6] border-r-[#22D3EE]" />
                  </div>
                  <div>
                    <p className="text-sm font-bold text-[#F8FAFC]">
                      {settings.apiMode === 'server'
                        ? 'Running Live Server Hybrid Retrieval & Grounded Answer...'
                        : settings.apiMode === 'live'
                        ? 'Running Live Qwen2.5-0.5B + LoRA Inference on Colab...'
                        : 'Running Structure-Aware Retrieval...'}
                    </p>
                    <p className="text-xs text-[#94A3B8]">
                      Mapping query over 1,037 ToC nodes and 777 leaf aliases
                    </p>
                  </div>
                </div>
                <DemoBadge
                  label={modeBadge.label}
                  variant={settings.apiMode === 'live' || settings.apiMode === 'server' ? 'live' : 'demo'}
                />
              </div>

              <div className="mt-5 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {PIPELINE_TRACE.map((step, i) => (
                  <div
                    key={step}
                    className="relative overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.03] p-3"
                  >
                    <div className="absolute inset-0 -translate-x-full animate-shimmer bg-gradient-to-r from-transparent via-[#8B5CF6]/10 to-transparent" />
                    <span className="font-mono text-[10px] font-bold text-[#22D3EE]">
                      STEP 0{i + 1}
                    </span>
                    <p className="mt-1 text-xs text-[#CBD5E1]">{step}</p>
                  </div>
                ))}
              </div>
            </GlassCard>
          )}

          {/* Empty Initial State */}
          {!loading && !result && !error && (
            <GlassCard className="border-dashed border-white/[0.14] p-10 text-center">
              <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl border border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-[#C4B5FD]">
                <Sparkles className="h-6 w-6" />
              </div>
              <h3 className="mt-4 text-base font-bold text-[#F8FAFC]">Ready for Retrieval</h3>
              <p className="mx-auto mt-1.5 max-w-lg text-xs leading-relaxed text-[#94A3B8]">
                Submit a question or click one of the curated Dive into Deep Learning examples to
                inspect predicted section details, alias, chapter, PDF page reference, and content preview.
              </p>
            </GlassCard>
          )}

          {/* Retrieval Response Card */}
          {!loading && result && (
            <GlassCard
              glow={result.resolutionStatus === 'failed' ? 'none' : 'purple'}
              className={`overflow-hidden p-6 ${
                result.resolutionStatus === 'failed' ? 'border-rose-500/40' : ''
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-4">
                <div className="flex flex-wrap items-center gap-2.5">
                  <h2 className="text-lg font-bold text-[#F8FAFC]">Retrieval Response</h2>
                  {result.isDemo ? (
                    <DemoBadge
                      label={
                        result.mode === 'mock' ? 'MOCK BACKEND OUTPUT' : 'DEMONSTRATION OUTPUT'
                      }
                      variant="demo"
                    />
                  ) : (
                    <DemoBadge
                      label={
                        result.mode === 'server'
                          ? 'LIVE SERVER OUTPUT (HYBRID RRF)'
                          : 'LIVE COLAB MODEL OUTPUT'
                      }
                      variant="live"
                    />
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${
                      result.resolutionStatus === 'failed'
                        ? 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                        : result.fallbackUsed
                        ? 'border-amber-400/35 bg-amber-400/10 text-amber-200'
                        : 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                    }`}
                  >
                    {result.resolutionStatus === 'failed' ? (
                      <AlertTriangle className="h-3.5 w-3.5" />
                    ) : result.fallbackUsed ? (
                      <ShieldAlert className="h-3.5 w-3.5" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5" />
                    )}
                    {result.predictionStatus}
                  </span>

                  {/* Render confidence strictly when backend explicitly supplies it */}
                  {typeof result.confidence === 'number' && (
                    <span className="rounded-full border border-[#8B5CF6]/35 bg-[#8B5CF6]/15 px-2.5 py-1 font-mono text-xs font-semibold text-[#DDD6FE]">
                      Conf: {(result.confidence * 100).toFixed(1)}%
                    </span>
                  )}

                  <span className="inline-flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1 font-mono text-xs text-[#CBD5E1]">
                    <Clock className="h-3 w-3 text-[#22D3EE]" />
                    {(result.latencyMs / 1000).toFixed(3)}s
                  </span>

                  <button
                    type="button"
                    onClick={() => void handleCopyResult()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.05] px-3 py-1 text-xs font-semibold text-[#F8FAFC] transition-colors hover:bg-white/[0.12]"
                  >
                    {copied ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-emerald-300" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5 text-[#22D3EE]" />
                        Copy Result
                      </>
                    )}
                  </button>
                  {result.resolutionStatus === 'resolved' && (
                    <button
                      type="button"
                      onClick={() => void handleCopyMarkdownCitation()}
                      className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-[#22D3EE]/30 bg-[#22D3EE]/10 px-3 py-1 text-xs font-semibold text-[#67E8F9] transition-colors hover:bg-[#22D3EE]/20"
                    >
                      {copiedCite ? (
                        <>
                          <Check className="h-3.5 w-3.5 text-emerald-300" />
                          Citation Copied
                        </>
                      ) : (
                        <>
                          <BookOpen className="h-3.5 w-3.5" />
                          Copy Citation MD
                        </>
                      )}
                    </button>
                  )}
                </div>
              </div>

              <p className="mt-3 rounded-xl border border-white/[0.06] bg-[#0D1222]/80 px-3.5 py-2 text-xs text-[#94A3B8]">
                {result.demoNotice}
              </p>

              {/* Alias Resolution Failure State (No Fabricated Fallback) */}
              {result.resolutionStatus === 'failed' ? (
                <div className="mt-5 space-y-4">
                  <div className="rounded-2xl border border-rose-500/35 bg-rose-500/10 p-5">
                    <div className="flex items-start gap-3">
                      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-300" />
                      <div>
                        <h3 className="text-sm font-bold text-rose-200">
                          Alias Resolution Failed
                        </h3>
                        <p className="mt-1 text-xs leading-relaxed text-rose-100/90">
                          {result.error ??
                            'The model output could not be mapped to a verified leaf section in the 777-section registry.'}
                        </p>
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
                      <p className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                        Parsed Alias Token
                      </p>
                      <p className="mt-1.5 font-mono text-xl font-bold text-amber-300">
                        {result.sectionAlias ?? 'None parsed'}
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
                      <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                        <Terminal className="h-3.5 w-3.5 text-[#22D3EE]" />
                        Raw Model Output
                      </div>
                      <pre className="mt-1.5 overflow-x-auto whitespace-pre-wrap font-mono text-xs text-[#CBD5E1]">
                        {result.rawModelOutput || '(empty output)'}
                      </pre>
                    </div>
                  </div>
                </div>
              ) : (
                <>
                  {/* Grounded Answer Synthesis (Primary Answer First) */}
                  {result.groundedAnswer && (
                    <div className="mt-5 rounded-2xl border border-[#22D3EE]/35 bg-gradient-to-br from-[#22D3EE]/[0.11] via-[#0D1222] to-[#8B5CF6]/[0.10] p-5 shadow-glow-accent">
                      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <Sparkles className="h-4 w-4 text-[#22D3EE]" />
                          <span className="text-xs font-bold uppercase tracking-wider text-[#67E8F9]">
                            Direct Grounded Answer with Page Citation
                          </span>
                        </div>
                        <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                          {result.groundedAnswer.generationMode} · Grounding {(result.groundedAnswer.faithfulnessProxy * 100).toFixed(0)}%
                        </span>
                      </div>
                      <p className="text-sm leading-relaxed text-[#F8FAFC] sm:text-[15px]">
                        {result.groundedAnswer.answer}
                      </p>
                      <p className="mt-2.5 font-mono text-[11px] text-[#94A3B8]">
                        {result.groundedAnswer.citation}
                      </p>
                    </div>
                  )}

                  {/* Structured Prediction Details */}
                  <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
                      <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                        <Layers className="h-3.5 w-3.5 text-[#8B5CF6]" />
                        Predicted Section Details
                      </div>
                      <p className="mt-1.5 text-sm font-bold text-[#F8FAFC]">
                        {result.predictedSection ?? '—'}
                      </p>
                      <code className="mt-1 block truncate font-mono text-[11px] text-[#94A3B8]">
                        {result.sectionId ?? '—'}
                      </code>
                    </div>

                    <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
                      <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                        <Tag className="h-3.5 w-3.5 text-[#22D3EE]" />
                        Alias Display
                      </div>
                      <p className="mt-1.5 font-mono text-2xl font-bold text-[#22D3EE]">
                        {result.sectionAlias ?? '—'}
                      </p>
                      <p className="mt-0.5 text-[11px] text-[#94A3B8]">
                        {result.matchScoreLabel ?? '2-char ToC alias token'}
                      </p>
                    </div>

                    <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
                      <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                        <BookOpen className="h-3.5 w-3.5 text-[#3B82F6]" />
                        Chapter Information
                      </div>
                      <p className="mt-1.5 text-sm font-bold text-[#F8FAFC]">
                        {result.chapter ?? '—'}
                      </p>
                      <p className="mt-1 truncate text-[11px] text-[#94A3B8]">
                        {result.hierarchyPath.join(' › ')}
                      </p>
                    </div>

                    <div className="rounded-xl border border-white/[0.08] bg-white/[0.025] p-4">
                      <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                        <FileText className="h-3.5 w-3.5 text-emerald-300" />
                        PDF Page Reference
                      </div>
                      <p className="mt-1.5 font-mono text-xl font-bold text-[#F8FAFC]">
                        {result.pdfPage ?? '—'}
                      </p>
                      <p className="mt-1 text-[11px] text-[#94A3B8]">Dive into Deep Learning</p>
                    </div>
                  </div>

                  {result.rawModelOutput && (
                    <div className="mt-3 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3.5 py-2 font-mono text-[11px] text-[#94A3B8]">
                      Raw Model Output: <span className="text-[#CBD5E1]">{result.rawModelOutput}</span>
                    </div>
                  )}

                  {/* Retrieved Content Preview */}
                  <div className="mt-5 rounded-2xl border border-white/[0.08] bg-[#0D1222]/90 p-5">
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-[#94A3B8]">
                        Retrieved Content Preview
                      </span>
                      {result.predictedSection && (
                        <button
                          type="button"
                          onClick={() => onNavigate('explorer', result.predictedSection ?? undefined)}
                          className="cursor-pointer text-xs font-semibold text-[#C4B5FD] transition-colors hover:text-[#22D3EE]"
                        >
                          Inspect in Knowledge Explorer →
                        </button>
                      )}
                    </div>
                    <p className="max-h-72 overflow-y-auto whitespace-pre-wrap text-sm leading-relaxed text-[#E2E8F0]">
                      {result.retrievedContent ?? 'No section text returned.'}
                    </p>
                  </div>

                  {/* Side-by-Side Flat BM25 Baseline Comparison */}
                  {compareBm25 && bm25Hits.length > 0 && (
                    <div className="mt-5 rounded-2xl border border-[#3B82F6]/25 bg-[#0D1222]/85 p-5">
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-2.5">
                        <span className="text-xs font-bold uppercase tracking-wider text-[#93C5FD]">
                          Flat BM25 Baseline Comparison (Top-3 Candidates)
                        </span>
                        <span className="font-mono text-[11px] text-[#94A3B8]">
                          {settings.apiMode === 'demo' ? 'ToC Token Baseline' : 'BM25Okapi (V4 Corpus)'}
                        </span>
                      </div>
                      <div className="mt-3 space-y-2.5">
                        {bm25Hits.map((hit, idx) => (
                          <div
                            key={`${hit.sectionId}-${idx}`}
                            className="flex flex-col justify-between gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3 sm:flex-row sm:items-center"
                          >
                            <div className="min-w-0">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="font-mono text-[10px] font-bold text-[#94A3B8]">
                                  #{idx + 1}
                                </span>
                                {hit.alias && (
                                  <span className="rounded bg-[#3B82F6]/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#93C5FD]">
                                    {hit.alias}
                                  </span>
                                )}
                                <span className="truncate text-xs font-semibold text-[#F8FAFC]">
                                  {hit.title}
                                </span>
                                {hit.sectionId === result.sectionId && (
                                  <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                                    Agrees with STAIR
                                  </span>
                                )}
                              </div>
                              <p className="mt-1 truncate text-[11px] text-[#94A3B8]">
                                {hit.chapterTitle} · p.{hit.page}
                                {hit.endPage > hit.page ? `–${hit.endPage}` : ''} · {hit.snippet}
                              </p>
                            </div>
                            <span className="shrink-0 font-mono text-xs text-[#67E8F9]">
                              Score: {hit.bm25Score.toFixed(2)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Side-by-Side Flat Dense RAG Comparison */}
                  {compareBm25 && flatRagHits.length > 0 && (
                    <div className="mt-4 rounded-2xl border border-amber-400/25 bg-[#0D1222]/85 p-5">
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-2.5">
                        <span className="text-xs font-bold uppercase tracking-wider text-amber-200">
                          Flat Dense RAG Baseline (512-Word Chunks · Top-3)
                        </span>
                        <span className="font-mono text-[11px] text-[#94A3B8]">
                          all-MiniLM-L6-v2 Cosine Index
                        </span>
                      </div>
                      <div className="mt-3 space-y-2.5">
                        {flatRagHits.map((hit, idx) => (
                          <div
                            key={`${hit.chunkId}-${idx}`}
                            className="flex flex-col justify-between gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3 sm:flex-row sm:items-center"
                          >
                            <div className="min-w-0">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="font-mono text-[10px] font-bold text-[#94A3B8]">
                                  #{idx + 1}
                                </span>
                                <span className="truncate text-xs font-semibold text-[#F8FAFC]">
                                  {hit.title}
                                </span>
                                {hit.sectionId === result.sectionId && (
                                  <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                                    Matches STAIR Section
                                  </span>
                                )}
                              </div>
                              <p className="mt-1 truncate text-[11px] text-[#94A3B8]">
                                {hit.chapterTitle} · p.{hit.page}
                                {hit.endPage > hit.page ? `–${hit.endPage}` : ''} · {hit.snippet}
                              </p>
                            </div>
                            <span className="shrink-0 font-mono text-xs text-amber-200">
                              Cos: {hit.similarityScore.toFixed(3)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </GlassCard>
          )}
        </div>

        {/* Right Column: Question History Panel */}
        <GlassCard className="flex flex-col p-5 xl:col-span-4">
          <div className="flex items-center justify-between border-b border-white/[0.07] pb-3.5">
            <div className="flex items-center gap-2">
              <History className="h-4 w-4 text-[#22D3EE]" />
              <h2 className="text-sm font-bold text-[#F8FAFC]">Question History</h2>
            </div>
            {history.length > 0 && (
              <button
                type="button"
                onClick={handleClearHistory}
                className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-[11px] font-semibold text-[#CBD5E1] transition-colors hover:border-rose-400/40 hover:text-rose-200"
              >
                <Trash2 className="h-3 w-3" />
                Clear History
              </button>
            )}
          </div>

          {history.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
              <History className="h-8 w-8 text-[#64748B]" />
              <p className="mt-3 text-xs font-semibold text-[#CBD5E1]">No queries yet</p>
              <p className="mt-1 max-w-xs text-[11px] leading-relaxed text-[#94A3B8]">
                Submitted questions and their predicted section aliases will appear here for quick replay.
              </p>
            </div>
          ) : (
            <div className="mt-3 max-h-[640px] space-y-2.5 overflow-y-auto pr-1">
              {history.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setQuestion(item.question);
                    setResult(item.result);
                    setError(null);
                    setCopied(false);
                  }}
                  className="w-full cursor-pointer rounded-xl border border-white/[0.07] bg-[#0D1222]/80 p-3 text-left transition-colors hover:border-[#8B5CF6]/45 hover:bg-white/[0.04]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="rounded bg-[#22D3EE]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#67E8F9]">
                      {item.sectionAlias} · {item.pdfPage}
                    </span>
                    <span className="font-mono text-[10px] text-[#64748B]">{item.timestamp}</span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-xs font-medium text-[#F8FAFC]">
                    {item.question}
                  </p>
                  <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] text-[#94A3B8]">
                    <span className="truncate">{item.predictedSection}</span>
                    <span
                      className={`shrink-0 font-mono text-[10px] ${
                        item.mode === 'server' || item.mode === 'live'
                          ? 'text-emerald-300'
                          : item.mode === 'mock'
                          ? 'text-[#C4B5FD]'
                          : 'text-amber-300'
                      }`}
                    >
                      {item.mode === 'server'
                        ? 'Server'
                        : item.mode === 'live'
                        ? 'Colab'
                        : item.mode === 'mock'
                        ? 'Mock'
                        : 'Demo'}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
}
