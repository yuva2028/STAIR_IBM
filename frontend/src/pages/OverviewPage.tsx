import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BookMarked,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  GitBranch,
  Layers,
  Radio,
  Server,
  Sparkles,
  Target,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DemoBadge } from '../components/ui/DemoBadge';
import { GlassCard } from '../components/ui/GlassCard';
import { StatCard } from '../components/ui/StatCard';
import { ErrorState, LoadingState } from '../components/ui/StateViews';
import { useSettings } from '../context/SettingsContext';
import { loadCompleteHierarchyDataset } from '../data/knowledgeData';
import { stairApi } from '../services/api';
import type { ApiHealthResponse, KnowledgeDataset, NavPageId, ProjectStatsPayload } from '../types/stair';

interface OverviewPageProps {
  onNavigate: (page: NavPageId, queryContext?: string) => void;
}

const STAT_ICONS = {
  'toc-nodes': GitBranch,
  'leaf-sections': Layers,
  'dataset-samples': Database,
  'test-samples': Target,
  'training-steps': CheckCircle2,
} as const;

const STAGE_TARGET_PAGES: Record<string, NavPageId> = {
  'd2l-pdf': 'project-info',
  'pdf-extraction': 'data-quality',
  'toc-processing': 'explorer',
  'section-registry': 'explorer',
  dataset: 'overview',
  'qwen-lora': 'evaluation',
  'alias-prediction': 'playground',
  'section-resolution': 'playground',
};

export function OverviewPage({ onNavigate }: OverviewPageProps) {
  const { settings, updateSettings } = useSettings();
  const [data, setData] = useState<ProjectStatsPayload | null>(null);
  const [health, setHealth] = useState<ApiHealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [datasetInfo, setDatasetInfo] = useState<KnowledgeDataset | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedStageId, setSelectedStageId] = useState<string>('qwen-lora');
  const [heroQuestion, setHeroQuestion] = useState('');

  const loadStats = useCallback(async () => {
    setLoading(true);
    setError(null);
    setHealthError(null);

    try {
      const [payload, healthRes, hierarchyRes] = await Promise.all([
        stairApi.fetchProjectStats(settings),
        stairApi.checkHealth(settings).catch((err: unknown) => {
          setHealthError(err instanceof Error ? err.message : 'Backend unreachable');
          return null;
        }),
        loadCompleteHierarchyDataset(),
      ]);
      setData(payload);
      setHealth(healthRes);
      setDatasetInfo(hierarchyRes.dataset);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load overview statistics');
    } finally {
      setLoading(false);
    }
  }, [settings]);

  useEffect(() => {
    void loadStats();
  }, [loadStats]);

  if (loading) {
    return <LoadingState message="Loading STAIR V3 overview metrics and live system telemetry..." />;
  }

  if (error || !data) {
    return (
      <ErrorState
        title="Overview data unavailable"
        message={error ?? 'No project statistics returned.'}
        onRetry={() => void loadStats()}
        onFallbackToDemo={
          settings.apiMode !== 'demo'
            ? () => updateSettings({ apiMode: 'demo' })
            : undefined
        }
      />
    );
  }

  const activeStage =
    data.architecturePipeline.find((s) => s.id === selectedStageId) ??
    data.architecturePipeline[0];

  const activeStageTargetPage = STAGE_TARGET_PAGES[activeStage.id] ?? 'overview';

  const milestones = data.completionMilestones ?? [];
  const overallProgress =
    milestones.length > 0
      ? Math.round(milestones.reduce((acc, m) => acc + m.percent, 0) / milestones.length)
      : 71;

  return (
    <div className="space-y-6">
      {/* Hero Header */}
      <GlassCard className="relative overflow-hidden p-6 sm:p-8">
        <div className="pointer-events-none absolute -top-24 -right-20 h-64 w-64 rounded-full bg-[#8B5CF6]/20 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-24 left-1/3 h-56 w-56 rounded-full bg-[#3B82F6]/15 blur-3xl" />

        <div className="relative flex flex-col justify-between gap-6 lg:flex-row lg:items-center">
          <div className="max-w-2xl">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-3 py-1 text-xs font-semibold text-[#DDD6FE]">
                <BookMarked className="h-3.5 w-3.5 text-[#22D3EE]" />
                STAIR V5 · Structure-Aware Retrieval
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] font-semibold text-emerald-300">
                <CheckCircle2 className="h-3 w-3" />
                0 Duplicate Groups
              </span>
              {settings.showDemoWatermarks && data.isDemo && (
                <DemoBadge label="Workspace Metrics · Local Archive" variant="verified" />
              )}
            </div>
            <h1 className="gradient-text mt-4 text-3xl font-extrabold tracking-tight sm:text-4xl">
              Intelligent Textbook Retrieval
            </h1>
            <p className="mt-2 text-sm leading-relaxed text-[#94A3B8] sm:text-base">
              Structure-aware AI retrieval combining boundary-cleaned ToC hierarchies, BM25 + dense RRF shortlisting, and instant server-side grounded answers without Google Colab dependencies.
            </p>

            {/* Direct Quick Answer Search Bar */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (heroQuestion.trim()) {
                  onNavigate('playground', heroQuestion.trim());
                } else {
                  onNavigate('playground');
                }
              }}
              className="mt-4 flex flex-col gap-2 sm:flex-row"
            >
              <input
                type="search"
                value={heroQuestion}
                onChange={(e) => setHeroQuestion(e.target.value)}
                placeholder="Ask any question directly (e.g., Explain scaled dot-product attention)..."
                aria-label="Ask STAIR live directly from overview"
                className="flex-1 rounded-xl border border-white/[0.14] bg-[#080B16]/85 px-4 py-2.5 text-sm text-[#F8FAFC] placeholder-[#64748B] focus:border-[#22D3EE]/60 focus:outline-none"
              />
              <button
                type="submit"
                className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#22D3EE] to-[#3B82F6] px-4 py-2.5 text-xs font-bold text-[#080B16] shadow-glow-accent transition-opacity hover:opacity-95 sm:text-sm"
              >
                <Sparkles className="h-4 w-4" />
                Retrieve Live Answer
              </button>
            </form>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('playground')}
              className="group inline-flex cursor-pointer items-center gap-2 rounded-xl bg-gradient-to-r from-[#8B5CF6] to-[#3B82F6] px-4 py-2.5 text-sm font-semibold text-white shadow-glow-primary transition-all duration-200 hover:opacity-95 active:scale-[0.98]"
            >
              <Sparkles className="h-4 w-4" />
              Open Playground
              <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('explorer')}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-white/15 bg-white/[0.05] px-4 py-2.5 text-sm font-semibold text-[#F8FAFC] transition-colors duration-200 hover:bg-white/[0.1]"
            >
              <GitBranch className="h-4 w-4 text-[#C4B5FD]" />
              Explorer / PDF
            </button>
            <button
              type="button"
              onClick={() => onNavigate('evaluation')}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[#22D3EE]/35 bg-[#22D3EE]/10 px-4 py-2.5 text-sm font-semibold text-[#67E8F9] transition-colors duration-200 hover:bg-[#22D3EE]/20"
            >
              <Target className="h-4 w-4" />
              Benchmarks
            </button>
          </div>
        </div>
      </GlassCard>

      {/* Live System Telemetry Strip: Backend Connection, Model Availability, Dataset Status */}
      <section aria-label="Live System Indicators" className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {/* Live Backend Connection Indicator */}
        <GlassCard
          hoverable
          onClick={() => onNavigate('settings')}
          className="flex items-center justify-between gap-3 p-4"
        >
          <div className="flex items-center gap-3 min-w-0">
            <div
              className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border ${
                settings.apiMode !== 'demo' && health?.status === 'ok'
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : settings.apiMode !== 'demo' && healthError
                  ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                  : 'border-amber-400/35 bg-amber-400/15 text-amber-300'
              }`}
            >
              <Server className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                Operating Mode &amp; API
              </p>
              <p className="truncate text-sm font-bold text-[#F8FAFC]">
                {settings.apiMode === 'demo'
                  ? 'DEMO MODE'
                  : health?.status === 'ok'
                  ? settings.apiMode === 'server'
                    ? 'LIVE SERVER MODE'
                    : settings.apiMode === 'live'
                    ? 'LIVE COLAB MODE'
                    : 'MOCK BACKEND MODE'
                  : 'Server Unreachable'}
              </p>
              <p className="truncate text-[11px] text-[#94A3B8]">
                {settings.apiMode === 'demo'
                  ? 'Browser demo datasets active'
                  : healthError ?? settings.backendBaseUrl}
              </p>
            </div>
          </div>
          <span className="relative flex h-3 w-3 shrink-0">
            <span
              className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-65 ${
                settings.apiMode !== 'demo' && health?.status === 'ok'
                  ? 'bg-emerald-400'
                  : settings.apiMode !== 'demo' && healthError
                  ? 'bg-rose-400'
                  : 'bg-amber-400'
              }`}
            />
            <span
              className={`relative inline-flex h-3 w-3 rounded-full ${
                settings.apiMode !== 'demo' && health?.status === 'ok'
                  ? 'bg-emerald-400'
                  : settings.apiMode !== 'demo' && healthError
                  ? 'bg-rose-400'
                  : 'bg-amber-400'
              }`}
            />
          </span>
        </GlassCard>

        {/* Model Availability Indicator */}
        <GlassCard
          hoverable
          onClick={() => onNavigate('playground')}
          className="flex items-center justify-between gap-3 p-4"
        >
          <div className="flex items-center gap-3 min-w-0">
            <div
              className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border ${
                health?.modelConnected
                  ? 'border-[#22D3EE]/40 bg-[#22D3EE]/15 text-[#67E8F9]'
                  : 'border-[#8B5CF6]/40 bg-[#8B5CF6]/15 text-[#C4B5FD]'
              }`}
            >
              <Radio className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                Retrieval Engine
              </p>
              <p className="truncate text-sm font-bold text-[#F8FAFC]">
                {health?.mode === 'server' && health?.modelConnected
                  ? 'Live Hybrid RRF Active'
                  : health?.modelConnected
                  ? 'Live Qwen2.5 LoRA Connected'
                  : settings.apiMode === 'server'
                  ? 'Live Server Connecting'
                  : settings.apiMode === 'live'
                  ? health?.colabStatus === 'unconfigured'
                    ? 'Colab URL Unconfigured'
                    : 'Colab Runtime Disconnected'
                  : 'Offline · Local Archive'}
              </p>
              <p className="truncate text-[11px] text-[#94A3B8]">
                {health?.modelConnected
                  ? health.message
                  : health?.message ?? 'Ready for direct server retrieval'}
              </p>
            </div>
          </div>
          <span
            className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${
              health?.modelConnected
                ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                : 'border-amber-400/35 bg-amber-400/10 text-amber-200'
            }`}
          >
            {health?.modelConnected ? 'LIVE' : settings.apiMode === 'mock' ? 'MOCK' : settings.apiMode === 'server' ? 'SERVER' : 'DEMO'}
          </span>
        </GlassCard>

        {/* Dataset Loading Status */}
        <GlassCard
          hoverable
          onClick={() => onNavigate('explorer')}
          className="flex items-center justify-between gap-3 p-4"
        >
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-[#22D3EE]/35 bg-[#22D3EE]/15 text-[#67E8F9]">
              <Database className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                Dataset Loading Status
              </p>
              <p className="truncate text-sm font-bold text-[#F8FAFC]">
                {datasetInfo && !datasetInfo.isSample
                  ? `Complete ToC (${datasetInfo.totalNodes.toLocaleString()} Nodes)`
                  : `Sample Fallback (${datasetInfo?.totalNodes ?? 304} Nodes)`}
              </p>
              <p className="truncate text-[11px] text-[#94A3B8]">
                {datasetInfo
                  ? `${datasetInfo.leafSections} leaf sections · 561 Q&A splits`
                  : '561 Q&A splits'}
              </p>
            </div>
          </div>
          <span
            className={`shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] font-semibold ${
              datasetInfo && !datasetInfo.isSample
                ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                : 'border-amber-400/35 bg-amber-400/10 text-amber-200'
            }`}
          >
            {datasetInfo && !datasetInfo.isSample ? 'READY' : 'SAMPLE'}
          </span>
        </GlassCard>
      </section>

      {/* V3 -> V4 -> V5 Research Progression Scorecard */}
      <GlassCard className="p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-3">
          <div>
            <h2 className="text-sm font-bold text-[#F8FAFC]">
              System Evolution: V3 Baseline → V4 Shortlist LoRA → V5 Hybrid Structure-Aware RAG
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Verified progression from full-ToC baseline to boundary-reconstructed hybrid retrieval
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('evaluation')}
            className="inline-flex cursor-pointer items-center gap-1 text-xs font-semibold text-[#22D3EE] hover:text-[#67E8F9]"
          >
            Full Ablation &amp; RAG Comparison <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="rounded-xl border border-white/[0.07] bg-[#0D1222]/80 p-3.5">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] font-bold text-amber-300">STAIR V3 (111 Test)</span>
              <span className="rounded bg-amber-400/15 px-2 py-0.5 font-mono text-[10px] text-amber-200">
                Full-ToC Prompt
              </span>
            </div>
            <p className="mt-2 font-mono text-2xl font-bold text-[#F8FAFC] tabular-nums">
              2.7% <span className="text-xs font-normal text-[#94A3B8]">Recall@1</span>
            </p>
            <p className="mt-1 text-xs text-[#94A3B8]">
              50.45% valid leaf · 105 duplicate groups degraded ranking · 1.937s latency
            </p>
          </div>

          <div className="rounded-xl border border-[#8B5CF6]/30 bg-[#8B5CF6]/[0.06] p-3.5">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] font-bold text-[#C4B5FD]">STAIR V4 LoRA (496 Test)</span>
              <span className="rounded bg-[#8B5CF6]/20 px-2 py-0.5 font-mono text-[10px] text-[#DDD6FE]">
                Top-20 Shortlist
              </span>
            </div>
            <p className="mt-2 font-mono text-2xl font-bold text-[#C4B5FD] tabular-nums">
              53.02% <span className="text-xs font-normal text-[#94A3B8]">Recall@1</span>
            </p>
            <p className="mt-1 text-xs text-[#94A3B8]">
              100.0% valid leaf adherence (496/496) · 0.537s T4 latency · 19.6× V3 Recall@1
            </p>
          </div>

          <div className="rounded-xl border border-[#22D3EE]/35 bg-[#22D3EE]/[0.07] p-3.5">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] font-bold text-[#67E8F9]">STAIR V5 Hybrid (738 Test)</span>
              <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                0 Dup · BM25+MiniLM
              </span>
            </div>
            <p className="mt-2 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
              70.87% <span className="text-xs font-normal text-[#94A3B8]">Page Hit@1</span>
            </p>
            <p className="mt-1 text-xs text-[#94A3B8]">
              69.11% Section Top-1 · 97.70% Top-20 vs 20.46% Flat 512w Dense RAG
            </p>
          </div>
        </div>
      </GlassCard>

      {/* 5 Animated Statistic Cards */}
      <section aria-label="Project Key Statistics" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
        {data.stats.map((stat) => {
          const Icon = STAT_ICONS[stat.id as keyof typeof STAT_ICONS] ?? Activity;
          return (
            <StatCard
              key={stat.id}
              label={stat.label}
              value={stat.value}
              sublabel={stat.sublabel}
              icon={Icon}
              accent={stat.accent}
              animate
            />
          );
        })}
      </section>

      {/* Model Info + Dataset Split Distribution */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Model Information Card */}
        <GlassCard className="p-6 lg:col-span-5">
          <div className="flex items-center justify-between border-b border-white/[0.07] pb-4">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-[#C4B5FD]">
                <Cpu className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-base font-bold text-[#F8FAFC]">Model Configuration</h2>
                <p className="text-xs text-[#94A3B8]">Qwen2.5-0.5B LoRA &amp; Hybrid Stack</p>
              </div>
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 text-xs font-semibold text-emerald-300">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              {data.modelInfo.trainingStatus}
            </span>
          </div>

          <dl className="mt-4 grid grid-cols-2 gap-3">
            <div className="col-span-2 rounded-xl border border-white/[0.06] bg-white/[0.025] p-3">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">Model</dt>
              <dd className="mt-1 font-mono text-sm font-semibold text-[#F8FAFC]">
                {data.modelInfo.model}
              </dd>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] p-3">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                Fine-tuning
              </dt>
              <dd className="mt-1 font-mono text-sm font-semibold text-[#C4B5FD]">
                {data.modelInfo.fineTuning}
              </dd>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] p-3">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                Training status
              </dt>
              <dd className="mt-1 font-mono text-sm font-semibold text-emerald-300">
                {data.modelInfo.trainingStatus}
              </dd>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] p-3">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">Rank</dt>
              <dd className="mt-1 font-mono text-lg font-bold text-[#F8FAFC] tabular-nums">
                {data.modelInfo.rank}
              </dd>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.025] p-3">
              <dt className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">Alpha</dt>
              <dd className="mt-1 font-mono text-lg font-bold text-[#22D3EE] tabular-nums">
                {data.modelInfo.alpha}
              </dd>
            </div>
          </dl>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.06] bg-[#0D1222]/80 px-3.5 py-2.5 text-xs text-[#94A3B8]">
            <span>Prompt Target</span>
            <code className="font-mono text-[11px] text-[#67E8F9]">{data.modelInfo.targetFormat}</code>
          </div>
        </GlassCard>

        {/* Dataset Split Visualization */}
        <GlassCard className="p-6 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-4">
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">Dataset Stratified Splits</h2>
              <p className="text-xs text-[#94A3B8]">
                2,261 clean V4 Q&amp;A samples across 775 leaf sections
              </p>
            </div>
            <span className="rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 font-mono text-xs text-[#CBD5E1]">
              Total: 2,261
            </span>
          </div>

          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.datasetSplits}
                layout="vertical"
                margin={{ top: 8, right: 24, left: 16, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" horizontal={false} />
                <XAxis
                  type="number"
                  stroke="#94A3B8"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="split"
                  stroke="#F8FAFC"
                  fontSize={12}
                  width={110}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                  contentStyle={{
                    backgroundColor: '#0D1222',
                    borderColor: 'rgba(139,92,246,0.35)',
                    borderRadius: '12px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                  formatter={(value: number, _name: string, props: { payload?: { share?: string } }) => [
                    `${value} samples (${props.payload?.share ?? ''})`,
                    'Count',
                  ]}
                />
                <Bar dataKey="count" radius={[0, 8, 8, 0]} barSize={26}>
                  {data.datasetSplits.map((entry) => (
                    <Cell key={entry.split} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-3 grid grid-cols-3 gap-3">
            {data.datasetSplits.map((s) => (
              <div
                key={s.split}
                className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-2.5 text-center"
              >
                <p className="text-[11px] text-[#94A3B8]">{s.split}</p>
                <p className="mt-0.5 font-mono text-base font-bold text-[#F8FAFC] tabular-nums">
                  {s.count}
                </p>
                <p className="font-mono text-[10px]" style={{ color: s.color }}>
                  {s.share}
                </p>
              </div>
            ))}
          </div>
        </GlassCard>
      </div>

      {/* System Architecture Visualization */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-4">
          <div>
            <h2 className="text-base font-bold text-[#F8FAFC]">STAIR V3 System Architecture</h2>
            <p className="text-xs text-[#94A3B8]">
              Interactive 8-stage retrieval pipeline — select any node to inspect artifacts and navigate
            </p>
          </div>
          <span className="font-mono text-xs text-[#22D3EE]">8-Stage Pipeline</span>
        </div>

        <div className="mt-5 overflow-x-auto pb-2">
          <div className="flex min-w-[820px] items-center justify-between gap-1.5">
            {data.architecturePipeline.map((stage, idx) => {
              const isSelected = stage.id === activeStage.id;
              return (
                <div key={stage.id} className="flex flex-1 items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setSelectedStageId(stage.id)}
                    className={`group flex w-full cursor-pointer flex-col rounded-xl border p-3 text-left transition-all duration-200 ${
                      isSelected
                        ? 'border-[#8B5CF6]/60 bg-gradient-to-b from-[#8B5CF6]/20 to-[#3B82F6]/10 shadow-glow-primary'
                        : 'border-white/[0.08] bg-[#0D1222]/70 hover:border-[#3B82F6]/45 hover:bg-white/[0.05]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[10px] font-bold text-[#22D3EE]">
                        0{stage.step}
                      </span>
                      <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[9px] text-[#CBD5E1]">
                        {stage.metricBadge}
                      </span>
                    </div>
                    <p className="mt-2 text-xs font-bold text-[#F8FAFC]">{stage.label}</p>
                    <p className="mt-0.5 truncate text-[10px] text-[#94A3B8]">{stage.shortTag}</p>
                  </button>
                  {idx < data.architecturePipeline.length - 1 && (
                    <ArrowRight className="h-4 w-4 shrink-0 text-[#3B82F6]/70" />
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Selected Stage Inspector */}
        <div className="mt-4 flex flex-col justify-between gap-3 rounded-xl border border-[#8B5CF6]/25 bg-[#0D1222]/85 p-4 sm:flex-row sm:items-center">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-md bg-[#8B5CF6]/20 px-2 py-0.5 font-mono text-xs font-semibold text-[#C4B5FD]">
                Stage 0{activeStage.step}
              </span>
              <h3 className="text-sm font-bold text-[#F8FAFC]">{activeStage.label}</h3>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-[#CBD5E1]">{activeStage.description}</p>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-3">
            <div className="rounded-xl border border-white/[0.08] bg-[#11182B] px-3 py-2">
              <p className="text-[10px] uppercase tracking-wider text-[#94A3B8]">Primary Artifact</p>
              <code className="mt-0.5 block font-mono text-xs text-[#22D3EE]">{activeStage.artifact}</code>
            </div>
            {activeStageTargetPage !== 'overview' && (
              <button
                type="button"
                onClick={() => onNavigate(activeStageTargetPage)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-3 py-2 text-xs font-semibold text-[#DDD6FE] transition-colors hover:bg-[#8B5CF6]/25"
              >
                Open View
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        </div>
      </GlassCard>

      {/* Project Completion Progress + Recent Activity + Investigation Status */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Project Completion Progress */}
        <GlassCard className="p-6 lg:col-span-5">
          <div className="flex items-center justify-between border-b border-white/[0.07] pb-4">
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">Project Completion Progress</h2>
              <p className="text-xs text-[#94A3B8]">STAIR V3 research &amp; engineering milestones</p>
            </div>
            <span className="font-mono text-lg font-bold text-[#22D3EE] tabular-nums">
              {overallProgress}%
            </span>
          </div>

          {/* Overall Progress Bar */}
          <div className="mt-4">
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-white/[0.07]">
              <div
                className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] via-[#3B82F6] to-[#22D3EE] transition-all duration-700"
                style={{ width: `${overallProgress}%` }}
              />
            </div>
          </div>

          <div className="mt-4 space-y-2.5">
            {milestones.map((ms) => (
              <div
                key={ms.id}
                className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    {ms.status === 'completed' ? (
                      <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                    ) : ms.status === 'in_progress' ? (
                      <Clock className="h-4 w-4 shrink-0 text-[#22D3EE]" />
                    ) : (
                      <span className="h-3.5 w-3.5 shrink-0 rounded-full border border-[#64748B]" />
                    )}
                    <span className="truncate text-xs font-semibold text-[#F8FAFC]">{ms.label}</span>
                  </div>
                  <span
                    className={`shrink-0 font-mono text-[11px] font-semibold tabular-nums ${
                      ms.status === 'completed'
                        ? 'text-emerald-300'
                        : ms.status === 'in_progress'
                        ? 'text-[#67E8F9]'
                        : 'text-[#94A3B8]'
                    }`}
                  >
                    {ms.percent}%
                  </span>
                </div>
                <p className="mt-1 pl-6 text-[11px] leading-snug text-[#94A3B8]">{ms.detail}</p>
              </div>
            ))}
          </div>
        </GlassCard>

        {/* Recent Project Activity & Investigation Status */}
        <div className="space-y-6 lg:col-span-7">
          <GlassCard className="p-6">
            <div className="flex items-center justify-between border-b border-white/[0.07] pb-4">
              <div>
                <h2 className="text-base font-bold text-[#F8FAFC]">Recent Investigation Activity</h2>
                <p className="text-xs text-[#94A3B8]">
                  Milestones across training, evaluation, and extraction audit
                </p>
              </div>
            </div>

            <div className="mt-4 space-y-3">
              {data.recentActivity.map((item) => {
                const badgeStyles =
                  item.status === 'completed'
                    ? 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300'
                    : item.status === 'warning'
                    ? 'border-amber-400/35 bg-amber-400/15 text-amber-200'
                    : item.status === 'validated'
                    ? 'border-[#22D3EE]/35 bg-[#22D3EE]/15 text-[#67E8F9]'
                    : 'border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-[#C4B5FD]';

                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onNavigate(item.targetPage)}
                    className="flex w-full cursor-pointer items-start justify-between gap-4 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3.5 text-left transition-colors duration-200 hover:border-[#8B5CF6]/35 hover:bg-white/[0.04]"
                  >
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${badgeStyles}`}>
                          {item.timestamp}
                        </span>
                        <h3 className="text-sm font-semibold text-[#F8FAFC]">{item.title}</h3>
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-[#94A3B8]">{item.detail}</p>
                    </div>
                    <ArrowRight className="mt-1 h-4 w-4 shrink-0 text-[#94A3B8]" />
                  </button>
                );
              })}
            </div>
          </GlassCard>

          <GlassCard className="p-5">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
              <div className="flex items-start gap-3">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-amber-400/35 bg-amber-400/15 text-amber-300">
                  <AlertTriangle className="h-4 w-4" />
                </div>
                <div>
                  <h3 className="text-sm font-bold text-[#F8FAFC]">
                    Root-Cause Investigation Summary
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-[#CBD5E1]">
                    101 of 146 multi-section PDF pages assigned identical text to every section,
                    creating 105 duplicate groups affecting 230 leaf sections—explaining why V3
                    Recall@1 is 2.7% despite 50.45% valid alias adherence.
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('data-quality')}
                className="shrink-0 cursor-pointer rounded-xl border border-[#22D3EE]/35 bg-[#22D3EE]/15 px-3.5 py-2 text-xs font-semibold text-[#67E8F9] transition-colors hover:bg-[#22D3EE]/25"
              >
                Inspect Lab →
              </button>
            </div>
          </GlassCard>
        </div>
      </div>
    </div>
  );
}
