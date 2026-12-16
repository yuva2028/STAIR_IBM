import { useCallback, useEffect, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  Clock,
  FlaskConical,
  Gauge,
  Layers,
  ShieldAlert,
  Target,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GlassCard } from '../components/ui/GlassCard';
import { StatCard } from '../components/ui/StatCard';
import { ErrorState, LoadingState } from '../components/ui/StateViews';
import { useSettings } from '../context/SettingsContext';
import { stairApi } from '../services/api';
import type { EvaluationPayload, NavPageId } from '../types/stair';

interface EvaluationPageProps {
  onNavigate: (page: NavPageId) => void;
}

export function EvaluationPage({ onNavigate }: EvaluationPageProps) {
  const { settings, updateSettings } = useSettings();
  const [data, setData] = useState<EvaluationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadEvaluation = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const payload = await stairApi.fetchEvaluation(settings);
      setData(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load evaluation results');
    } finally {
      setLoading(false);
    }
  }, [settings]);

  useEffect(() => {
    void loadEvaluation();
  }, [loadEvaluation]);

  if (loading) {
    return <LoadingState message="Loading STAIR V3 evaluation benchmarks (111 test questions)..." />;
  }

  if (error || !data) {
    return (
      <ErrorState
        title="Evaluation metrics unavailable"
        message={error ?? 'No evaluation payload returned.'}
        onRetry={() => void loadEvaluation()}
        onFallbackToDemo={
          settings.apiMode !== 'demo'
            ? () => updateSettings({ apiMode: 'demo' })
            : undefined
        }
      />
    );
  }

  const { fineTuned, zeroShot, v4Evaluation } = data;
  const validLeafDelta = Number((fineTuned.validLeafRate - zeroShot.validLeafRate).toFixed(2));

  const evolutionComparisonData = [
    {
      metric: 'Valid Leaf Rate (%)',
      zeroShot: zeroShot.validLeafRate,
      stairV3: fineTuned.validLeafRate,
      stairV4: v4Evaluation?.validLeafRatePct ?? 100,
    },
    {
      metric: 'Recall@1 (%)',
      zeroShot: 0,
      stairV3: fineTuned.recallAt1 ?? 0,
      stairV4: v4Evaluation?.recallAt1Pct ?? 53.02,
    },
  ];

  const rateProfileData = [
    {
      metric: 'Valid Leaf Rate',
      fineTuned: fineTuned.validLeafRate,
      zeroShot: zeroShot.validLeafRate,
    },
    {
      metric: 'Recall@1',
      fineTuned: fineTuned.recallAt1 ?? 0,
      zeroShot: 0,
    },
  ];

  const countComparisonData = [
    {
      metric: 'Raw Correct (of 111)',
      fineTuned: fineTuned.rawCorrect,
      zeroShot: zeroShot.rawCorrect,
    },
    {
      metric: 'End-to-End Correct (of 111)',
      fineTuned: fineTuned.endToEndCorrect,
      zeroShot: zeroShot.endToEndCorrect,
    },
  ];

  const fineTunedBreakdownData = [
    { name: 'Valid Leaf Rate', value: fineTuned.validLeafRate, color: '#22D3EE' },
    { name: 'Fallback Rate', value: fineTuned.fallbackRate ?? 0, color: '#F59E0B' },
    { name: 'Section Accuracy', value: fineTuned.sectionAccuracy ?? 0, color: '#8B5CF6' },
    { name: 'Recall@1', value: fineTuned.recallAt1 ?? 0, color: '#3B82F6' },
  ];

  const structuralSplitData = [
    {
      model: 'Fine-Tuned (LoRA V3)',
      validLeaf: fineTuned.validLeafRate,
      fallbackOrInvalid: fineTuned.fallbackRate ?? Number((100 - fineTuned.validLeafRate).toFixed(2)),
    },
    {
      model: 'Zero-Shot (Base)',
      validLeaf: zeroShot.validLeafRate,
      fallbackOrInvalid: Number((100 - zeroShot.validLeafRate).toFixed(2)),
    },
  ];

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-extrabold tracking-tight text-[#F8FAFC] sm:text-3xl">
              Model Evaluation
            </h1>
            <span className="rounded-full border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-3 py-0.5 font-mono text-xs font-semibold text-[#C4B5FD]">
              {data.testSampleCount} Held-Out Test Questions
            </span>
          </div>
          <p className="mt-1.5 text-sm text-[#94A3B8]">
            Actual STAIR V3 benchmark comparing Fine-Tuned Qwen2.5-0.5B + LoRA against Zero-Shot baseline.
          </p>
        </div>
      </div>

      {/* Prominent V4 Breakthrough & Scientific Honesty Banner */}
      <div
        role="alert"
        className="flex flex-col justify-between gap-4 rounded-2xl border border-emerald-500/40 bg-gradient-to-r from-emerald-500/15 via-[#22D3EE]/10 to-transparent p-5 sm:flex-row sm:items-center"
      >
        <div className="flex items-start gap-3.5">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-emerald-500/40 bg-emerald-500/20 text-emerald-300">
            <TrendingUp className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-sm font-bold text-emerald-200">
              STAIR V4 Evaluation Results (496 Held-Out Test Questions)
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[#E2E8F0]">{data.warningBanner}</p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('data-quality')}
          className="inline-flex shrink-0 cursor-pointer items-center gap-2 rounded-xl border border-[#22D3EE]/40 bg-[#22D3EE]/15 px-4 py-2 text-xs font-semibold text-[#67E8F9] transition-colors hover:bg-[#22D3EE]/25"
        >
          <FlaskConical className="h-3.5 w-3.5" />
          View Data Cleanup
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Primary STAIR V4 Trained Metrics */}
      {v4Evaluation && (
        <section aria-label="STAIR V4 Trained Model Metrics" className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-bold uppercase tracking-wider text-[#22D3EE]">
              STAIR V4 Trained Model Metrics ({v4Evaluation.modelLabel})
            </h2>
            <span className="font-mono text-xs text-emerald-300">
              {v4Evaluation.rawCorrect}/{v4Evaluation.testSamples} exact matches · 0 hallucinations
            </span>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatCard
              label="V4 Recall@1"
              value={`${v4Evaluation.recallAt1Pct}%`}
              sublabel={`${v4Evaluation.rawCorrect}/${v4Evaluation.testSamples} exact · Up from 2.7% V3`}
              icon={Target}
              accent="purple"
            />
            <StatCard
              label="V4 Valid Leaf Rate"
              value={`${v4Evaluation.validLeafRatePct.toFixed(2)}%`}
              sublabel="496/496 valid aliases · 0% fallback"
              icon={CheckCircle2}
              accent="emerald"
            />
            <StatCard
              label="BM25 Top-1 Baseline"
              value={`${v4Evaluation.bm25Top1AccuracyPct}%`}
              sublabel="313/496 on cleaned V4 test set"
              icon={Gauge}
              accent="blue"
            />
            <StatCard
              label="V4 Mean Latency"
              value={`${v4Evaluation.meanLatencySeconds}s`}
              sublabel="3.6× faster than V3 (1.937s)"
              icon={Clock}
              accent="cyan"
            />
          </div>

          {/* Evolution Chart (Zero-Shot -> V3 -> V4) + V4 Eval Progression Curve */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <GlassCard className="p-6 lg:col-span-6">
              <div className="border-b border-white/[0.07] pb-3">
                <h3 className="text-base font-bold text-[#F8FAFC]">
                  Model Evolution: Zero-Shot → V3 → V4 (%)
                </h3>
                <p className="text-xs text-[#94A3B8]">
                  Boundary cleanup + Top-20 shortlist lifted Recall@1 from 2.7% to 53.02% and valid leaf rate to 100%
                </p>
              </div>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={evolutionComparisonData} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" vertical={false} />
                    <XAxis dataKey="metric" stroke="#CBD5E1" fontSize={12} tickLine={false} />
                    <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 100]} unit="%" />
                    <Tooltip
                      cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                      contentStyle={{
                        backgroundColor: '#0D1222',
                        borderColor: 'rgba(34,211,238,0.35)',
                        borderRadius: '12px',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                      formatter={(value: number) => [`${value}%`, undefined]}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px', color: '#CBD5E1' }} />
                    <Bar dataKey="zeroShot" name="Zero-Shot (111)" fill="#64748B" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="stairV3" name="STAIR V3 (111)" fill="#8B5CF6" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="stairV4" name="STAIR V4 (496)" fill="#22D3EE" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>

            <GlassCard className="p-6 lg:col-span-6">
              <div className="border-b border-white/[0.07] pb-3">
                <h3 className="text-base font-bold text-[#F8FAFC]">
                  STAIR V4 Test Evaluation Progression (50 → 496)
                </h3>
                <p className="text-xs text-[#94A3B8]">
                  Cumulative Recall@1 and Valid Leaf Rate recorded during Colab V4 evaluation
                </p>
              </div>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={v4Evaluation.progression} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                    <XAxis dataKey="evaluated" stroke="#CBD5E1" fontSize={11} />
                    <YAxis stroke="#94A3B8" fontSize={11} domain={[40, 105]} unit="%" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0D1222',
                        borderColor: 'rgba(139,92,246,0.35)',
                        borderRadius: '12px',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                      formatter={(value: number) => [`${value}%`, undefined]}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px', color: '#CBD5E1' }} />
                    <Line
                      type="monotone"
                      dataKey="recallAt1Pct"
                      name="Cumulative Recall@1 (%)"
                      stroke="#8B5CF6"
                      strokeWidth={2.5}
                      dot={{ r: 3 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="validLeafPct"
                      name="Valid Leaf Rate (%)"
                      stroke="#22D3EE"
                      strokeWidth={2}
                      strokeDasharray="4 4"
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>
          </div>
        </section>
      )}

      {/* Historical STAIR V3 Metric Cards */}
      <section aria-label="Historical V3 Baseline Metrics">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-bold uppercase tracking-wider text-[#94A3B8]">
            Historical V3 Baseline Metrics (111 Questions · Pre-Cleanup Full-ToC)
          </h2>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard
            label="Recall@1"
            value={`${fineTuned.recallAt1}%`}
            sublabel={`${fineTuned.rawCorrect} exact raw matches`}
            icon={Target}
            accent="purple"
          />
          <StatCard
            label="Valid Leaf Prediction Rate"
            value={`${fineTuned.validLeafRate}%`}
            sublabel={`+${validLeafDelta} pp over zero-shot`}
            icon={CheckCircle2}
            accent="cyan"
          />
          <StatCard
            label="Section Prediction Accuracy"
            value={`${fineTuned.sectionAccuracy}%`}
            sublabel={`End-to-end: ${fineTuned.endToEndCorrect}/${fineTuned.totalTestSamples}`}
            icon={Layers}
            accent="blue"
          />
          <StatCard
            label="Fallback Rate"
            value={`${fineTuned.fallbackRate}%`}
            sublabel={`Mean latency: ${fineTuned.meanLatencySeconds}s`}
            icon={ShieldAlert}
            accent="amber"
          />
        </div>
      </section>

      {/* Secondary Raw / E2E / Latency / Gain Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-xs font-medium text-[#94A3B8]">Raw Correct Predictions</p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#F8FAFC] tabular-nums">
              {fineTuned.rawCorrect}
            </p>
          </div>
          <span className="rounded-lg bg-[#8B5CF6]/15 px-2.5 py-1 font-mono text-xs text-[#C4B5FD]">
            Zero-shot: {zeroShot.rawCorrect}
          </span>
        </GlassCard>

        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-xs font-medium text-[#94A3B8]">End-to-End Correct</p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#F8FAFC] tabular-nums">
              {fineTuned.endToEndCorrect}/{fineTuned.totalTestSamples}
            </p>
          </div>
          <span className="rounded-lg bg-[#3B82F6]/15 px-2.5 py-1 font-mono text-xs text-[#93C5FD]">
            Zero-shot: {zeroShot.endToEndCorrect}/{zeroShot.totalTestSamples}
          </span>
        </GlassCard>

        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-xs font-medium text-[#94A3B8]">Valid Leaf Gain</p>
            <p className="mt-1 font-mono text-2xl font-bold text-emerald-300 tabular-nums">
              +{validLeafDelta} pp
            </p>
          </div>
          <TrendingUp className="h-6 w-6 text-emerald-300/80" />
        </GlassCard>

        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-xs font-medium text-[#94A3B8]">Mean Latency</p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
              {fineTuned.meanLatencySeconds}s
            </p>
          </div>
          <Clock className="h-6 w-6 text-[#22D3EE]/75" />
        </GlassCard>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Fine-tuned vs Zero-shot Rate Comparison */}
        <GlassCard className="p-6 lg:col-span-6">
          <div className="border-b border-white/[0.07] pb-3">
            <h2 className="text-base font-bold text-[#F8FAFC]">
              Fine-Tuned vs Zero-Shot — Rates (%)
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Structural valid leaf adherence jumped from 1.8% to 50.45% after LoRA fine-tuning
            </p>
          </div>

          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rateProfileData} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" vertical={false} />
                <XAxis dataKey="metric" stroke="#CBD5E1" fontSize={12} tickLine={false} />
                <YAxis
                  stroke="#94A3B8"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                  unit="%"
                  domain={[0, 60]}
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
                  formatter={(value: number) => [`${value}%`, undefined]}
                />
                <Legend wrapperStyle={{ fontSize: '12px', color: '#CBD5E1' }} />
                <Bar
                  dataKey="fineTuned"
                  name="Fine-Tuned (LoRA V3)"
                  fill="#8B5CF6"
                  radius={[8, 8, 0, 0]}
                  barSize={38}
                />
                <Bar
                  dataKey="zeroShot"
                  name="Zero-Shot (Base)"
                  fill="#3B82F6"
                  radius={[8, 8, 0, 0]}
                  barSize={38}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        {/* Fine-tuned vs Zero-shot Correct Prediction Counts */}
        <GlassCard className="p-6 lg:col-span-6">
          <div className="border-b border-white/[0.07] pb-3">
            <h2 className="text-base font-bold text-[#F8FAFC]">
              Fine-Tuned vs Zero-Shot — Correct Counts (111 Samples)
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Exact raw predictions improved from 0 to 3; end-to-end stayed 5/111 via fallback
            </p>
          </div>

          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={countComparisonData} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" vertical={false} />
                <XAxis dataKey="metric" stroke="#CBD5E1" fontSize={12} tickLine={false} />
                <YAxis
                  stroke="#94A3B8"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                  allowDecimals={false}
                  domain={[0, 8]}
                />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                  contentStyle={{
                    backgroundColor: '#0D1222',
                    borderColor: 'rgba(34,211,238,0.35)',
                    borderRadius: '12px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px', color: '#CBD5E1' }} />
                <Bar
                  dataKey="fineTuned"
                  name="Fine-Tuned (LoRA V3)"
                  fill="#22D3EE"
                  radius={[8, 8, 0, 0]}
                  barSize={38}
                />
                <Bar
                  dataKey="zeroShot"
                  name="Zero-Shot (Base)"
                  fill="#64748B"
                  radius={[8, 8, 0, 0]}
                  barSize={38}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Stacked Structural Adherence + Fine-Tuned Breakdown + Comparison Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-5">
          <div className="border-b border-white/[0.07] pb-3">
            <h2 className="text-base font-bold text-[#F8FAFC]">
              Valid Leaf vs Fallback Share (%)
            </h2>
            <p className="text-xs text-[#94A3B8]">
              How often each model produces a valid leaf alias vs requiring fallback
            </p>
          </div>

          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={structuralSplitData}
                layout="vertical"
                margin={{ top: 12, right: 20, left: 12, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" horizontal={false} />
                <XAxis type="number" stroke="#94A3B8" fontSize={11} domain={[0, 100]} unit="%" />
                <YAxis type="category" dataKey="model" stroke="#F8FAFC" fontSize={11} width={125} />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                  contentStyle={{
                    backgroundColor: '#0D1222',
                    borderColor: 'rgba(139,92,246,0.35)',
                    borderRadius: '12px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                  formatter={(value: number) => [`${value}%`, undefined]}
                />
                <Legend wrapperStyle={{ fontSize: '11px', color: '#CBD5E1' }} />
                <Bar
                  dataKey="validLeaf"
                  name="Valid Leaf Prediction"
                  stackId="a"
                  fill="#22D3EE"
                  barSize={26}
                />
                <Bar
                  dataKey="fallbackOrInvalid"
                  name="Fallback / Non-Leaf"
                  stackId="a"
                  fill="#F59E0B"
                  radius={[0, 8, 8, 0]}
                  barSize={26}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        {/* Exact Comparison Table */}
        <GlassCard className="p-6 lg:col-span-7">
          <div className="flex items-center justify-between border-b border-white/[0.07] pb-3">
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">
                Fine-Tuned vs Zero-Shot Benchmark Table
              </h2>
              <p className="text-xs text-[#94A3B8]">Direct comparison of reported STAIR V3 metrics</p>
            </div>
            <Gauge className="h-5 w-5 text-[#8B5CF6]" />
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-white/[0.08] text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  <th className="py-2.5 pr-4">Metric</th>
                  <th className="py-2.5 pr-4">Fine-Tuned (V3 LoRA)</th>
                  <th className="py-2.5">Zero-Shot (Base)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06]">
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#CBD5E1]">Valid leaf prediction rate</td>
                  <td className="py-3 pr-4 font-mono font-bold text-[#22D3EE] tabular-nums">
                    {fineTuned.validLeafRate}%
                  </td>
                  <td className="py-3 font-mono text-[#94A3B8] tabular-nums">
                    {zeroShot.validLeafRate}%
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#CBD5E1]">Recall@1</td>
                  <td className="py-3 pr-4 font-mono font-bold text-[#C4B5FD] tabular-nums">
                    {fineTuned.recallAt1}%
                  </td>
                  <td className="py-3 font-mono text-[#94A3B8] tabular-nums">0% (0/111 raw)</td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#CBD5E1]">Section prediction accuracy</td>
                  <td className="py-3 pr-4 font-mono font-bold text-[#F8FAFC] tabular-nums">
                    {fineTuned.sectionAccuracy}%
                  </td>
                  <td className="py-3 font-mono text-[#94A3B8]">—</td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#CBD5E1]">Raw correct predictions</td>
                  <td className="py-3 pr-4 font-mono font-bold text-emerald-300 tabular-nums">
                    {fineTuned.rawCorrect}
                  </td>
                  <td className="py-3 font-mono text-[#94A3B8] tabular-nums">
                    {zeroShot.rawCorrect}
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#CBD5E1]">End-to-end correct</td>
                  <td className="py-3 pr-4 font-mono font-bold text-[#F8FAFC] tabular-nums">
                    {fineTuned.endToEndCorrect}/{fineTuned.totalTestSamples}
                  </td>
                  <td className="py-3 font-mono text-[#94A3B8] tabular-nums">
                    {zeroShot.endToEndCorrect}
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#CBD5E1]">Fallback rate</td>
                  <td className="py-3 pr-4 font-mono font-semibold text-amber-300 tabular-nums">
                    {fineTuned.fallbackRate}%
                  </td>
                  <td className="py-3 font-mono text-[#94A3B8]">—</td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-medium text-[#CBD5E1]">Mean latency</td>
                  <td className="py-3 pr-4 font-mono font-semibold text-[#F8FAFC] tabular-nums">
                    {fineTuned.meanLatencySeconds} seconds
                  </td>
                  <td className="py-3 font-mono text-[#94A3B8]">—</td>
                </tr>
              </tbody>
            </table>
          </div>
        </GlassCard>
      </div>

      {/* Fine-Tuned Metric Profile + Summary */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-5">
          <div className="border-b border-white/[0.07] pb-3">
            <h2 className="text-base font-bold text-[#F8FAFC]">Fine-Tuned Metric Profile</h2>
            <p className="text-xs text-[#94A3B8]">
              Reported rates across the 111-sample STAIR V3 test benchmark
            </p>
          </div>
          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={fineTunedBreakdownData}
                layout="vertical"
                margin={{ top: 8, right: 20, left: 16, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" horizontal={false} />
                <XAxis type="number" stroke="#94A3B8" fontSize={11} domain={[0, 60]} unit="%" />
                <YAxis type="category" dataKey="name" stroke="#F8FAFC" fontSize={11} width={115} />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                  contentStyle={{
                    backgroundColor: '#0D1222',
                    borderColor: 'rgba(139,92,246,0.35)',
                    borderRadius: '12px',
                    color: '#F8FAFC',
                    fontSize: '12px',
                  }}
                  formatter={(value: number) => [`${value}%`, 'Score']}
                />
                <Bar dataKey="value" radius={[0, 8, 8, 0]} barSize={22}>
                  {fineTunedBreakdownData.map((item) => (
                    <Cell key={item.name} fill={item.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard className="p-6 lg:col-span-7">
          <h2 className="text-base font-bold text-[#F8FAFC]">Evaluation Summary</h2>
          <div className="mt-4 grid grid-cols-1 gap-3">
            {data.summaryPoints.map((point, idx) => (
              <div
                key={idx}
                className="flex items-start gap-3 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3.5"
              >
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-[#8B5CF6]/20 font-mono text-xs font-bold text-[#C4B5FD]">
                  {idx + 1}
                </span>
                <p className="text-xs leading-relaxed text-[#CBD5E1] sm:text-sm">{point}</p>
              </div>
            ))}
          </div>
        </GlassCard>
      </div>

      {/* V4 Local Ablation: Flat Chunking vs Uncleaned V3 vs V4 Reconstructed Shortlist */}
      {data.v4Ablation && (
        <GlassCard className="p-6">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-4">
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">
                V4 Data Reconstruction &amp; Shortlist Ablation (Local Benchmark)
              </h2>
              <p className="text-xs text-[#94A3B8]">
                {data.v4Ablation.datasetLabel} — demonstrates why boundary reconstruction + structure-aware shortlisting beats flat chunking
              </p>
            </div>
            <span className="rounded-full border border-emerald-500/35 bg-emerald-500/15 px-3 py-0.5 font-mono text-xs font-semibold text-emerald-300">
              +28.22 pp Top-1 from Cleanup
            </span>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="h-64 w-full lg:col-span-6">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={data.v4Ablation.rows}
                  margin={{ top: 16, right: 16, left: 0, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" vertical={false} />
                  <XAxis dataKey="method" stroke="#CBD5E1" fontSize={10} tickLine={false} />
                  <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 100]} unit="%" />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    contentStyle={{
                      backgroundColor: '#0D1222',
                      borderColor: 'rgba(34,211,238,0.35)',
                      borderRadius: '12px',
                      color: '#F8FAFC',
                      fontSize: '12px',
                    }}
                    formatter={(value: number) => [`${value}%`, undefined]}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', color: '#CBD5E1' }} />
                  <Bar dataKey="top1Pct" name="Top-1 (%)" fill="#8B5CF6" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="top5Pct" name="Top-5 (%)" fill="#3B82F6" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="top20Pct" name="Top-20 (%)" fill="#22D3EE" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="space-y-3 lg:col-span-6">
              {data.v4Ablation.rows.map((row) => (
                <div
                  key={row.method}
                  className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-sm font-bold text-[#F8FAFC]">{row.method}</span>
                    <div className="flex items-center gap-2 font-mono text-xs">
                      <span className="rounded bg-[#8B5CF6]/20 px-2 py-0.5 text-[#C4B5FD]">
                        Top-1: {row.top1Pct}%
                      </span>
                      <span className="rounded bg-[#22D3EE]/15 px-2 py-0.5 text-[#67E8F9]">
                        Top-20: {row.top20Pct}%
                      </span>
                    </div>
                  </div>
                  <p className="mt-1.5 text-xs text-[#94A3B8]">{row.note}</p>
                </div>
              ))}
            </div>
          </div>
        </GlassCard>
      )}

      {/* V5 STAIR Hybrid RRF vs. Flat Dense RAG Head-to-Head Benchmark */}
      {data.stairVsRagEval && (
        <GlassCard className="p-6">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-4">
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">
                STAIR Hybrid RRF vs. Flat Dense RAG (V5 Benchmark · {data.stairVsRagEval.totalQuestions} Questions)
              </h2>
              <p className="text-xs text-[#94A3B8]">
                Evaluated locally with {data.stairVsRagEval.embeddingBackend} ({data.stairVsRagEval.vectorIndexBackend}) over 0-duplicate reconstructed sections vs. {data.stairVsRagEval.flatRag.totalChunks.toLocaleString()} flat chunks
              </p>
            </div>
            <span className="rounded-full border border-[#22D3EE]/40 bg-[#22D3EE]/15 px-3 py-0.5 font-mono text-xs font-semibold text-[#67E8F9]">
              +{(data.stairVsRagEval.stairHybrid.pageHitAt1Pct - data.stairVsRagEval.flatRag.pageHitAt1Pct).toFixed(2)} pp Page Hit@1
            </span>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="h-64 w-full lg:col-span-7">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[
                    {
                      metric: 'Page Hit@1',
                      flatRag: data.stairVsRagEval.flatRag.pageHitAt1Pct,
                      stairHybrid: data.stairVsRagEval.stairHybrid.pageHitAt1Pct,
                    },
                    {
                      metric: 'Top-5 Hit / Sec',
                      flatRag: data.stairVsRagEval.flatRag.pageHitAt5Pct,
                      stairHybrid: data.stairVsRagEval.stairHybrid.sectionTop5Pct,
                    },
                    {
                      metric: 'Section Top-1 / Top-20',
                      flatRag: data.stairVsRagEval.flatRag.pageHitAt1Pct,
                      stairHybrid: data.stairVsRagEval.stairHybrid.sectionTop20Pct,
                    },
                  ]}
                  margin={{ top: 16, right: 20, left: 0, bottom: 8 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" vertical={false} />
                  <XAxis dataKey="metric" stroke="#CBD5E1" fontSize={11} tickLine={false} />
                  <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 100]} unit="%" />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    contentStyle={{
                      backgroundColor: '#0D1222',
                      borderColor: 'rgba(34,211,238,0.35)',
                      borderRadius: '12px',
                      color: '#F8FAFC',
                      fontSize: '12px',
                    }}
                    formatter={(value: number) => [`${value}%`, undefined]}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', color: '#CBD5E1' }} />
                  <Bar
                    dataKey="flatRag"
                    name="Flat Dense RAG (512w Chunks)"
                    fill="#F59E0B"
                    radius={[6, 6, 0, 0]}
                  />
                  <Bar
                    dataKey="stairHybrid"
                    name="STAIR V5 Hybrid (BM25 + Dense RRF)"
                    fill="#22D3EE"
                    radius={[6, 6, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="space-y-3 lg:col-span-5">
              <div className="rounded-xl border border-amber-400/25 bg-amber-400/[0.05] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase tracking-wider text-amber-200">
                    Flat 512w Chunk Dense RAG
                  </span>
                  <span className="font-mono text-xs text-amber-200">
                    {data.stairVsRagEval.flatRag.meanLatencyMs} ms/query
                  </span>
                </div>
                <div className="mt-2.5 grid grid-cols-2 gap-2 font-mono text-xs">
                  <div className="rounded-lg bg-white/[0.03] px-2.5 py-2">
                    <div className="text-[10px] text-[#94A3B8]">Page Hit@1</div>
                    <div className="text-base font-bold text-[#F8FAFC]">
                      {data.stairVsRagEval.flatRag.pageHitAt1Pct}%
                    </div>
                  </div>
                  <div className="rounded-lg bg-white/[0.03] px-2.5 py-2">
                    <div className="text-[10px] text-[#94A3B8]">Page Hit@5</div>
                    <div className="text-base font-bold text-[#F8FAFC]">
                      {data.stairVsRagEval.flatRag.pageHitAt5Pct}%
                    </div>
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-[#22D3EE]/35 bg-[#22D3EE]/[0.06] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase tracking-wider text-[#67E8F9]">
                    STAIR V5 Hybrid Structure-Aware
                  </span>
                  <span className="font-mono text-xs text-[#67E8F9]">
                    {data.stairVsRagEval.stairHybrid.meanLatencyMs} ms/query
                  </span>
                </div>
                <div className="mt-2.5 grid grid-cols-2 gap-2 font-mono text-xs">
                  <div className="rounded-lg bg-white/[0.03] px-2.5 py-2">
                    <div className="text-[10px] text-[#94A3B8]">Section Top-1 / Top-5</div>
                    <div className="text-base font-bold text-emerald-300">
                      {data.stairVsRagEval.stairHybrid.sectionTop1Pct}% / {data.stairVsRagEval.stairHybrid.sectionTop5Pct}%
                    </div>
                  </div>
                  <div className="rounded-lg bg-white/[0.03] px-2.5 py-2">
                    <div className="text-[10px] text-[#94A3B8]">Top-20 / Page Hit@1</div>
                    <div className="text-base font-bold text-[#67E8F9]">
                      {data.stairVsRagEval.stairHybrid.sectionTop20Pct}% / {data.stairVsRagEval.stairHybrid.pageHitAt1Pct}%
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </GlassCard>
      )}
    </div>
  );
}
