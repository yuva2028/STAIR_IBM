import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertOctagon,
  ArrowRight,
  CheckCircle2,
  Clock,
  CopyX,
  FileCheck2,
  FileWarning,
  FlaskConical,
  Scissors,
  Sparkles,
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
import { GlassCard } from '../components/ui/GlassCard';
import { StatCard } from '../components/ui/StatCard';
import { EmptyState, ErrorState, LoadingState } from '../components/ui/StateViews';
import { useSettings } from '../context/SettingsContext';
import { stairApi } from '../services/api';
import type { DataQualityPayload, SectionReconstructionItem } from '../types/stair';

type StatusFilter = 'all' | 'Validated' | 'Not Yet Reconstructed';

export function DataQualityLabPage() {
  const { settings, updateSettings } = useSettings();
  const [data, setData] = useState<DataQualityPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<StatusFilter>('all');
  const [selectedId, setSelectedId] = useState<string>('sec_0042_derivatives_and_differentiation');
  const [activePipelineStep, setActivePipelineStep] = useState<number>(4);
  const [diffMode, setDiffMode] = useState<'split' | 'unified'>('split');

  const loadDataQuality = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const payload = await stairApi.fetchDataQuality(settings);
      setData(payload);
      if (payload.sections.length > 0) {
        setSelectedId(payload.sections[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load Data Quality Lab report');
    } finally {
      setLoading(false);
    }
  }, [settings]);

  useEffect(() => {
    void loadDataQuality();
  }, [loadDataQuality]);

  const filteredSections = useMemo<SectionReconstructionItem[]>(() => {
    if (!data) return [];
    if (filter === 'all') return data.sections;
    return data.sections.filter((s) => s.status === filter);
  }, [data, filter]);

  const activeSection = useMemo<SectionReconstructionItem | null>(() => {
    if (filteredSections.length === 0) return null;
    return (
      filteredSections.find((s) => s.id === selectedId) ?? filteredSections[0]
    );
  }, [filteredSections, selectedId]);

  if (loading) {
    return <LoadingState message="Loading multi-section extraction investigation and reconstructions..." />;
  }

  if (error || !data) {
    return (
      <ErrorState
        title="Data Quality Lab unavailable"
        message={error ?? 'No extraction quality data returned.'}
        onRetry={() => void loadDataQuality()}
        onFallbackToDemo={
          settings.apiMode !== 'demo'
            ? () => updateSettings({ apiMode: 'demo' })
            : undefined
        }
      />
    );
  }

  const validatedSections = data.sections.filter((s) => s.status === 'Validated');
  const pendingSections = data.sections.filter((s) => s.status === 'Not Yet Reconstructed');

  const similarityChartData = validatedSections.map((s) => ({
    name: s.sectionTitle.length > 18 ? `${s.sectionTitle.slice(0, 16)}…` : s.sectionTitle,
    fullName: s.sectionTitle,
    similarity: s.similarityPercent ?? 0,
    pages: s.pages,
  }));

  const multiSectionAuditChartData = [
    {
      label: 'Identical Text Assigned',
      count: data.stats.identicalTextPages,
      color: '#F43F5E',
    },
    {
      label: 'Distinct / Partial Text',
      count: data.stats.multiSectionPagesInvestigated - data.stats.identicalTextPages,
      color: '#22D3EE',
    },
  ];

  const activeStepMeta =
    data.pipelineSteps.find((s) => s.step === activePipelineStep) ?? data.pipelineSteps[0];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-extrabold tracking-tight text-[#F8FAFC] sm:text-3xl">
              Data Quality Lab
            </h1>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#22D3EE]/40 bg-[#22D3EE]/15 px-3 py-0.5 text-xs font-semibold text-[#67E8F9]">
              <FlaskConical className="h-3.5 w-3.5" />
              Extraction Investigation &amp; Reconstruction
            </span>
          </div>
          <p className="mt-1.5 text-sm text-[#94A3B8]">
            Diagnosing multi-section PDF page collisions across 777 leaf sections and validating boundary-aware sibling removal.
          </p>
        </div>
      </div>

      {/* Investigation Findings KPIs */}
      <section aria-label="Extraction Investigation Findings" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Multi-Section Pages Investigated"
          value={data.stats.multiSectionPagesInvestigated.toString()}
          sublabel="PDF pages hosting 2+ sibling headings"
          icon={FileWarning}
          accent="purple"
        />
        <StatCard
          label="Pages with Identical Section Text"
          value={data.stats.identicalTextPages.toString()}
          sublabel="69.2% of multi-section pages collided"
          icon={AlertOctagon}
          accent="amber"
        />
        <StatCard
          label="Exact Duplicate Groups"
          value={data.stats.exactDuplicateGroups.toString()}
          sublabel="Identical text clusters in sections.json"
          icon={CopyX}
          accent="blue"
        />
        <StatCard
          label="Sections in Duplicate Groups"
          value={data.stats.sectionsInDuplicateGroups.toString()}
          sublabel={`29.6% of ${data.stats.totalLeafSections} leaf sections affected`}
          icon={Scissors}
          accent="cyan"
        />
      </section>

      {/* V4 Batch Reconstruction Improvement Summary */}
      {data.v4Audit && (
        <GlassCard className="border-emerald-500/30 bg-gradient-to-r from-emerald-500/[0.08] via-[#22D3EE]/[0.06] to-transparent p-5">
          <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
            <div className="flex items-start gap-3.5">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-emerald-500/35 bg-emerald-500/15 text-emerald-300">
                <CheckCircle2 className="h-5 w-5" />
              </div>
              <div>
                <h2 className="text-sm font-bold text-emerald-200">
                  V4 Batch Boundary Reconstruction Applied Across Full Corpus
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-[#E2E8F0]">
                  Trimmed <span className="font-mono font-semibold text-white">{data.v4Audit.sections_trimmed}/{data.v4Audit.total_sections}</span>{' '}
                  sections, removing{' '}
                  <span className="font-mono font-semibold text-[#67E8F9]">
                    {data.v4Audit.total_sibling_chars_removed.toLocaleString()}
                  </span>{' '}
                  leaked sibling/intro characters and cutting duplicate groups from{' '}
                  <span className="font-mono font-semibold text-rose-300">
                    {data.v4Audit.before_duplicate_groups}
                  </span>{' '}
                  to{' '}
                  <span className="font-mono font-semibold text-emerald-300">
                    {data.v4Audit.after_duplicate_groups}
                  </span>{' '}
                  (output saved separately in{' '}
                  <code className="font-mono text-[#CBD5E1]">sections_reconstructed_v4.json</code>).
                </p>
              </div>
            </div>
            <div className="grid shrink-0 grid-cols-2 gap-2.5 sm:flex">
              <div className="rounded-xl border border-white/[0.08] bg-[#0D1222]/85 px-3.5 py-2 text-center">
                <p className="text-[10px] uppercase tracking-wider text-[#94A3B8]">Dup Groups</p>
                <p className="font-mono text-sm font-bold text-emerald-300">
                  {data.v4Audit.before_duplicate_groups} → {data.v4Audit.after_duplicate_groups}
                </p>
              </div>
              <div className="rounded-xl border border-white/[0.08] bg-[#0D1222]/85 px-3.5 py-2 text-center">
                <p className="text-[10px] uppercase tracking-wider text-[#94A3B8]">V4 Dataset</p>
                <p className="font-mono text-sm font-bold text-[#67E8F9]">2,261 Q&amp;A</p>
              </div>
            </div>
          </div>
        </GlassCard>
      )}

      {/* Explanatory Reconstruction Pipeline */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-4">
          <div>
            <h2 className="text-base font-bold text-[#F8FAFC]">
              Boundary-Aware Section Reconstruction Pipeline
            </h2>
            <p className="text-xs text-[#94A3B8]">
              How corrupted multi-section page dumps are isolated into clean textbook sections
            </p>
          </div>
          <span className="font-mono text-xs text-[#22D3EE]">6-Stage Repair Flow</span>
        </div>

        <div className="mt-5 overflow-x-auto pb-2">
          <div className="flex min-w-[780px] items-center justify-between gap-2">
            {data.pipelineSteps.map((step, idx) => {
              const isSelected = step.step === activePipelineStep;
              return (
                <div key={step.id} className="flex flex-1 items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setActivePipelineStep(step.step)}
                    className={`flex w-full cursor-pointer flex-col rounded-xl border p-3 text-left transition-all duration-200 ${
                      isSelected
                        ? 'border-[#22D3EE]/55 bg-gradient-to-b from-[#22D3EE]/15 to-[#3B82F6]/10 shadow-glow-accent'
                        : 'border-white/[0.08] bg-[#0D1222]/80 hover:border-[#8B5CF6]/45 hover:bg-white/[0.05]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[10px] font-bold text-[#8B5CF6]">
                        0{step.step}
                      </span>
                      <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[9px] text-[#CBD5E1]">
                        {step.detail}
                      </span>
                    </div>
                    <p className="mt-2 text-xs font-bold text-[#F8FAFC]">{step.label}</p>
                  </button>
                  {idx < data.pipelineSteps.length - 1 && (
                    <ArrowRight className="h-4 w-4 shrink-0 text-[#22D3EE]/70" />
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="mt-4 rounded-xl border border-[#22D3EE]/25 bg-[#0D1222]/85 p-4">
          <div className="flex items-center gap-2">
            <span className="rounded-md bg-[#22D3EE]/15 px-2 py-0.5 font-mono text-xs font-semibold text-[#67E8F9]">
              Step 0{activeStepMeta.step}
            </span>
            <h3 className="text-sm font-bold text-[#F8FAFC]">{activeStepMeta.label}</h3>
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-[#CBD5E1]">
            {activeStepMeta.description}
          </p>
        </div>
      </GlassCard>

      {/* Validated Examples Table + Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Validated Table + Multi-page audit bar */}
        <GlassCard className="p-6 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-3">
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">
                Validated Reconstruction Benchmarks
              </h2>
              <p className="text-xs text-[#94A3B8]">
                Click any row to inspect side-by-side text and sibling removal below
              </p>
            </div>
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-0.5 text-xs font-semibold text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              4 Validated
            </span>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-white/[0.08] text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  <th className="py-2.5 pr-4">Section</th>
                  <th className="py-2.5 pr-4">Pages</th>
                  <th className="py-2.5 pr-4">Similarity</th>
                  <th className="py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06]">
                {validatedSections.map((row) => {
                  const isCurrent = activeSection?.id === row.id;
                  return (
                    <tr
                      key={row.id}
                      onClick={() => {
                        setFilter('all');
                        setSelectedId(row.id);
                      }}
                      className={`cursor-pointer transition-colors ${
                        isCurrent ? 'bg-[#8B5CF6]/15' : 'hover:bg-white/[0.04]'
                      }`}
                    >
                      <td className="py-3 pr-4 font-semibold text-[#F8FAFC]">
                        <div className="flex items-center gap-2">
                          <span className="rounded bg-[#22D3EE]/15 px-1.5 py-0.5 font-mono text-[10px] text-[#67E8F9]">
                            {row.alias}
                          </span>
                          <span>{row.sectionTitle}</span>
                        </div>
                      </td>
                      <td className="py-3 pr-4 font-mono text-[#CBD5E1] tabular-nums">
                        {row.pages}
                      </td>
                      <td className="py-3 pr-4 font-mono font-bold text-emerald-300 tabular-nums">
                        {row.similarityPercent?.toFixed(2)}%
                      </td>
                      <td className="py-3">
                        <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                          <CheckCircle2 className="h-3 w-3" />
                          Validated
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Multi-section page breakdown */}
          <div className="mt-6 border-t border-white/[0.07] pt-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-[#94A3B8]">
              146 Multi-Section Pages Audit Breakdown
            </h3>
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {multiSectionAuditChartData.map((item) => (
                <div
                  key={item.label}
                  className="flex items-center justify-between rounded-xl border border-white/[0.06] bg-white/[0.02] p-3"
                >
                  <div className="flex items-center gap-2.5">
                    <span
                      className="h-3 w-3 rounded-full"
                      style={{ backgroundColor: item.color }}
                    />
                    <span className="text-xs text-[#CBD5E1]">{item.label}</span>
                  </div>
                  <span className="font-mono text-base font-bold text-[#F8FAFC] tabular-nums">
                    {item.count} pages
                  </span>
                </div>
              ))}
            </div>
          </div>
        </GlassCard>

        {/* Similarity Bar Chart */}
        <GlassCard className="p-6 lg:col-span-5">
          <div className="border-b border-white/[0.07] pb-3">
            <h2 className="text-base font-bold text-[#F8FAFC]">
              Reconstruction Similarity (%)
            </h2>
            <p className="text-xs text-[#94A3B8]">
              All 4 validated reconstructions exceed 98.7% PDF ground-truth match
            </p>
          </div>

          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={similarityChartData}
                margin={{ top: 16, right: 12, left: 0, bottom: 16 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" vertical={false} />
                <XAxis
                  dataKey="name"
                  stroke="#CBD5E1"
                  fontSize={10}
                  tickLine={false}
                  interval={0}
                  angle={-12}
                  textAnchor="end"
                  height={48}
                />
                <YAxis
                  stroke="#94A3B8"
                  fontSize={11}
                  domain={[95, 100]}
                  unit="%"
                  tickLine={false}
                  axisLine={false}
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
                  formatter={(value: number) => [`${value.toFixed(2)}%`, 'Similarity']}
                />
                <Bar dataKey="similarity" radius={[8, 8, 0, 0]} barSize={36}>
                  {similarityChartData.map((_, idx) => (
                    <Cell
                      key={idx}
                      fill={idx % 2 === 0 ? '#22D3EE' : '#8B5CF6'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Section Reconstruction Comparison Interface */}
      <GlassCard className="p-6">
        <div className="flex flex-col justify-between gap-4 border-b border-white/[0.08] pb-4 md:flex-row md:items-center">
          <div>
            <h2 className="text-lg font-bold text-[#F8FAFC]">
              Section Reconstruction Comparison Interface
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Explicitly separates validated reconstructions from pending duplicate-group sections
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {(
              [
                { id: 'all', label: `All (${data.sections.length})` },
                { id: 'Validated', label: `Validated (${validatedSections.length})` },
                {
                  id: 'Not Yet Reconstructed',
                  label: `Not Yet Reconstructed (${pendingSections.length})`,
                },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`cursor-pointer rounded-xl border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  filter === tab.id
                    ? 'border-[#8B5CF6]/50 bg-[#8B5CF6]/20 text-white'
                    : 'border-white/10 bg-white/[0.03] text-[#94A3B8] hover:text-white'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {/* Selector Pills */}
        <div className="mt-4 flex flex-wrap gap-2">
          {filteredSections.map((sec) => {
            const isSelected = activeSection?.id === sec.id;
            const isValidated = sec.status === 'Validated';
            return (
              <button
                key={sec.id}
                type="button"
                onClick={() => setSelectedId(sec.id)}
                className={`inline-flex cursor-pointer items-center gap-2 rounded-xl border px-3 py-2 text-xs font-semibold transition-all duration-150 ${
                  isSelected
                    ? isValidated
                      ? 'border-emerald-400/50 bg-emerald-500/15 text-white shadow-glow-accent'
                      : 'border-amber-400/50 bg-amber-400/15 text-white'
                    : 'border-white/[0.08] bg-[#0D1222]/80 text-[#CBD5E1] hover:border-white/20'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    isValidated ? 'bg-emerald-400' : 'bg-amber-400'
                  }`}
                />
                <span>{sec.sectionTitle}</span>
                <span className="font-mono text-[10px] text-[#94A3B8]">p.{sec.pages}</span>
                {sec.similarityPercent !== null ? (
                  <span className="font-mono text-[10px] text-emerald-300">
                    {sec.similarityPercent.toFixed(2)}%
                  </span>
                ) : (
                  <span className="font-mono text-[10px] text-amber-300">Pending</span>
                )}
              </button>
            );
          })}
        </div>

        {/* Comparison Detail View */}
        {!activeSection ? (
          <div className="mt-6">
            <EmptyState
              title="No sections in selected filter"
              description="Reset the status filter to inspect validated and pending reconstructions."
              actionLabel="Show All Sections"
              onAction={() => setFilter('all')}
            />
          </div>
        ) : (
          <div className="mt-6 space-y-5">
            {/* Top Status & Metrics Bar */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <div className="rounded-xl border border-white/[0.08] bg-white/[0.02] p-3.5">
                <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  Validation Status
                </p>
                <div className="mt-1.5">
                  {activeSection.status === 'Validated' ? (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-0.5 text-xs font-semibold text-emerald-300">
                      <FileCheck2 className="h-3.5 w-3.5" />
                      Validated
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/35 bg-amber-400/15 px-2.5 py-0.5 text-xs font-semibold text-amber-200">
                      <Clock className="h-3.5 w-3.5" />
                      Not Yet Reconstructed
                    </span>
                  )}
                </div>
              </div>

              <div className="rounded-xl border border-white/[0.08] bg-white/[0.02] p-3.5">
                <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  Similarity Score
                </p>
                <p
                  className={`mt-1 font-mono text-xl font-bold tabular-nums ${
                    activeSection.similarityPercent !== null
                      ? 'text-emerald-300'
                      : 'text-amber-300'
                  }`}
                >
                  {activeSection.similarityPercent !== null
                    ? `${activeSection.similarityPercent.toFixed(2)}%`
                    : 'Pending'}
                </p>
              </div>

              <div className="rounded-xl border border-white/[0.08] bg-white/[0.02] p-3.5">
                <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  Original Chars
                </p>
                <p className="mt-1 font-mono text-xl font-bold text-[#F8FAFC] tabular-nums">
                  {activeSection.originalCharCount.toLocaleString()}
                </p>
              </div>

              <div className="rounded-xl border border-white/[0.08] bg-white/[0.02] p-3.5">
                <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  Reconstructed Chars
                </p>
                <p className="mt-1 font-mono text-xl font-bold text-[#22D3EE] tabular-nums">
                  {activeSection.reconstructedCharCount !== null
                    ? activeSection.reconstructedCharCount.toLocaleString()
                    : '—'}
                </p>
              </div>

              <div className="rounded-xl border border-white/[0.08] bg-white/[0.02] p-3.5">
                <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                  Removed Sibling Chars
                </p>
                <p className="mt-1 font-mono text-xl font-bold text-rose-300 tabular-nums">
                  {activeSection.removedSiblingChars !== null
                    ? `-${activeSection.removedSiblingChars.toLocaleString()}`
                    : 'Pending'}
                </p>
              </div>
            </div>

            {/* Removed Sibling Content Banner */}
            <div className="rounded-2xl border border-white/[0.08] bg-[#0D1222]/90 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Scissors className="h-4 w-4 text-[#8B5CF6]" />
                  <span className="text-xs font-bold uppercase tracking-wider text-[#F8FAFC]">
                    Removed Sibling Content ({activeSection.chapter} · p.{activeSection.pages})
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-xs text-[#94A3B8]">
                    Alias: {activeSection.alias} · Group Size: {activeSection.duplicateGroupSize}
                  </span>
                  <div className="inline-flex rounded-lg border border-white/10 bg-white/[0.03] p-0.5">
                    <button
                      type="button"
                      onClick={() => setDiffMode('split')}
                      className={`cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                        diffMode === 'split'
                          ? 'bg-[#8B5CF6]/25 text-[#DDD6FE]'
                          : 'text-[#94A3B8] hover:text-white'
                      }`}
                    >
                      Side-by-Side
                    </button>
                    <button
                      type="button"
                      onClick={() => setDiffMode('unified')}
                      className={`cursor-pointer rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                        diffMode === 'unified'
                          ? 'bg-[#22D3EE]/20 text-[#67E8F9]'
                          : 'text-[#94A3B8] hover:text-white'
                      }`}
                    >
                      Unified Diff
                    </button>
                  </div>
                </div>
              </div>
              <div className="mt-2.5 flex flex-wrap gap-2">
                {activeSection.removedSiblingSections.map((sib) => (
                  <span
                    key={sib}
                    className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-200"
                  >
                    {sib}
                  </span>
                ))}
              </div>
              {activeSection.originalCharCount > 0 && activeSection.removedSiblingChars !== null && (
                <div className="mt-3">
                  <div className="mb-1 flex justify-between font-mono text-[10px] text-[#94A3B8]">
                    <span>Boundary Isolation Ratio</span>
                    <span>
                      {((activeSection.removedSiblingChars / activeSection.originalCharCount) * 100).toFixed(1)}% sibling noise stripped
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#22D3EE] to-emerald-400"
                      style={{
                        width: `${Math.max(
                          6,
                          100 - (activeSection.removedSiblingChars / activeSection.originalCharCount) * 100
                        )}%`,
                      }}
                    />
                  </div>
                </div>
              )}
              {activeSection.removedSiblingPreview && (
                <pre className="mt-3 overflow-x-auto whitespace-pre-wrap rounded-xl border border-rose-500/20 bg-rose-950/20 p-3 font-mono text-xs leading-relaxed text-rose-100/90">
                  {activeSection.removedSiblingPreview}
                </pre>
              )}
              <p className="mt-2.5 text-xs text-[#94A3B8]">{activeSection.notes}</p>
            </div>

            {diffMode === 'unified' ? (
              <div className="rounded-2xl border border-[#22D3EE]/30 bg-[#0D1222]/95 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-2.5">
                  <span className="text-xs font-bold uppercase tracking-wider text-[#67E8F9]">
                    Unified Boundary Diff Stream
                  </span>
                  <div className="flex items-center gap-3 font-mono text-[11px]">
                    <span className="text-rose-300">- Removed Sibling Block</span>
                    <span className="text-emerald-300">+ Clean Target Section</span>
                  </div>
                </div>
                {activeSection.removedSiblingPreview && (
                  <div className="rounded-xl border-l-2 border-rose-500 bg-rose-500/[0.08] p-3 font-mono text-xs leading-relaxed text-rose-200 line-through decoration-rose-400/60">
                    - {activeSection.removedSiblingPreview}
                  </div>
                )}
                <pre className="max-h-96 overflow-y-auto whitespace-pre-wrap rounded-xl border-l-2 border-emerald-400 bg-emerald-500/[0.07] p-3 font-mono text-xs leading-relaxed text-emerald-100">
                  {activeSection.reconstructedText
                    ? `+ ${activeSection.reconstructedText}`
                    : activeSection.originalText}
                </pre>
              </div>
            ) : (
            /* Side-by-side Original vs Reconstructed Text */
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {/* Original Extracted Text */}
              <div className="flex flex-col rounded-2xl border border-rose-500/25 bg-[#0D1222]/95 p-4">
                <div className="mb-3 flex items-center justify-between border-b border-white/[0.07] pb-2.5">
                  <span className="text-xs font-bold uppercase tracking-wider text-rose-300">
                    Original Extracted Text (sections.json)
                  </span>
                  <span className="font-mono text-[11px] text-[#94A3B8]">
                    {activeSection.originalCharCount.toLocaleString()} chars
                  </span>
                </div>
                <pre className="max-h-96 flex-1 overflow-y-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-[#CBD5E1]">
                  {activeSection.originalText}
                </pre>
              </div>

              {/* Reconstructed PDF Text */}
              <div
                className={`flex flex-col rounded-2xl border p-4 ${
                  activeSection.reconstructedText
                    ? 'border-emerald-500/30 bg-[#0D1222]/95'
                    : 'border-amber-400/25 bg-[#0D1222]/70'
                }`}
              >
                <div className="mb-3 flex items-center justify-between border-b border-white/[0.07] pb-2.5">
                  <span
                    className={`text-xs font-bold uppercase tracking-wider ${
                      activeSection.reconstructedText ? 'text-emerald-300' : 'text-amber-300'
                    }`}
                  >
                    Reconstructed PDF Text
                  </span>
                  <span className="font-mono text-[11px] text-[#94A3B8]">
                    {activeSection.reconstructedCharCount !== null
                      ? `${activeSection.reconstructedCharCount.toLocaleString()} chars`
                      : 'Not Yet Reconstructed'}
                  </span>
                </div>

                {activeSection.reconstructedText ? (
                  <pre className="max-h-96 flex-1 overflow-y-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-[#E2E8F0]">
                    {activeSection.reconstructedText}
                  </pre>
                ) : (
                  <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
                    <Sparkles className="h-8 w-8 text-amber-300/75" />
                    <p className="mt-3 text-sm font-semibold text-[#F8FAFC]">
                      Pending Boundary Reconstruction
                    </p>
                    <p className="mt-1.5 max-w-sm text-xs leading-relaxed text-[#94A3B8]">
                      This section belongs to an active multi-section duplicate group in{' '}
                      <code className="font-mono text-[#CBD5E1]">sections.json</code> and has not
                      yet been isolated or similarity-validated against the raw PDF.
                    </p>
                  </div>
                )}
              </div>
            </div>
            )}
          </div>
        )}
      </GlassCard>
    </div>
  );
}
