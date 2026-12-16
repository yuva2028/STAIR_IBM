import {
  AlertTriangle,
  BookOpen,
  Cloud,
  Compass,
  Cpu,
  HardDrive,
  Layers,
  Rocket,
  Server,
  Target,
} from 'lucide-react';
import { GlassCard } from '../components/ui/GlassCard';
import { PROJECT_INFO_DATA } from '../data/projectData';
import type { NavPageId } from '../types/stair';

interface ProjectInfoPageProps {
  onNavigate: (page: NavPageId) => void;
}

export function ProjectInfoPage({ onNavigate }: ProjectInfoPageProps) {
  const info = PROJECT_INFO_DATA;

  const specCards = [
    { label: 'Project', value: info.project, icon: Compass, accent: 'text-[#C4B5FD]' },
    { label: 'Book', value: info.book, icon: BookOpen, accent: 'text-[#22D3EE]' },
    { label: 'Base model', value: info.baseModel, icon: Cpu, accent: 'text-[#93C5FD]' },
    {
      label: 'Fine-tuning',
      value: `${info.fineTuning} (r=${info.loraRank}, α=${info.loraAlpha})`,
      icon: Layers,
      accent: 'text-[#C4B5FD]',
    },
    { label: 'Framework', value: info.framework, icon: Server, accent: 'text-emerald-300' },
    { label: 'Development environment', value: info.environment, icon: Cloud, accent: 'text-[#67E8F9]' },
    { label: 'Compute', value: info.compute, icon: Cpu, accent: 'text-amber-300' },
    { label: 'Storage', value: info.storage, icon: HardDrive, accent: 'text-[#93C5FD]' },
  ];

  return (
    <div className="space-y-6">
      {/* Header */}
      <GlassCard className="p-6 sm:p-8">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <span className="rounded-full border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-3 py-1 font-mono text-xs font-semibold text-[#C4B5FD]">
              Architecture &amp; Research Dossier
            </span>
            <h1 className="mt-3 text-2xl font-extrabold tracking-tight text-[#F8FAFC] sm:text-3xl">
              {info.fullName}
            </h1>
            <p className="mt-1.5 text-sm text-[#94A3B8]">
              Textbook Corpus: <span className="font-semibold text-[#F8FAFC]">{info.book}</span> ·{' '}
              {info.bookAuthors}
            </p>
          </div>
          <div className="flex flex-wrap gap-2.5">
            <button
              type="button"
              onClick={() => onNavigate('evaluation')}
              className="cursor-pointer rounded-xl border border-white/15 bg-white/[0.05] px-4 py-2 text-xs font-semibold text-[#F8FAFC] transition-colors hover:bg-white/[0.1]"
            >
              Evaluation Results
            </button>
            <button
              type="button"
              onClick={() => onNavigate('data-quality')}
              className="cursor-pointer rounded-xl border border-[#22D3EE]/35 bg-[#22D3EE]/15 px-4 py-2 text-xs font-semibold text-[#67E8F9] transition-colors hover:bg-[#22D3EE]/25"
            >
              Data Quality Findings
            </button>
          </div>
        </div>
      </GlassCard>

      {/* Core Specifications Grid */}
      <section aria-label="Technical Environment Specifications" className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {specCards.map((item) => {
          const Icon = item.icon;
          return (
            <GlassCard key={item.label} hoverable glow="purple" className="p-4">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-wider text-[#94A3B8]">
                  {item.label}
                </span>
                <Icon className={`h-4 w-4 ${item.accent}`} />
              </div>
              <p className="mt-2 font-mono text-sm font-bold text-[#F8FAFC] sm:text-base">
                {item.value}
              </p>
            </GlassCard>
          );
        })}
      </section>

      {/* Objectives, Limitations, Future Work */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Objectives */}
        <GlassCard className="p-6">
          <div className="flex items-center gap-2.5 border-b border-white/[0.07] pb-3.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-[#C4B5FD]">
              <Target className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">Project Objectives</h2>
              <p className="text-xs text-[#94A3B8]">Core research goals</p>
            </div>
          </div>
          <ul className="mt-4 space-y-3">
            {info.objectives.map((obj, idx) => (
              <li
                key={idx}
                className="flex items-start gap-2.5 text-xs leading-relaxed text-[#CBD5E1] sm:text-sm"
              >
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#8B5CF6]" />
                <span>{obj}</span>
              </li>
            ))}
          </ul>
        </GlassCard>

        {/* Current Limitations */}
        <GlassCard className="p-6">
          <div className="flex items-center gap-2.5 border-b border-white/[0.07] pb-3.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-400/35 bg-amber-400/15 text-amber-300">
              <AlertTriangle className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">Current Limitations</h2>
              <p className="text-xs text-[#94A3B8]">Observed bottlenecks in V3</p>
            </div>
          </div>
          <ul className="mt-4 space-y-3">
            {info.limitations.map((lim, idx) => (
              <li
                key={idx}
                className="flex items-start gap-2.5 text-xs leading-relaxed text-[#CBD5E1] sm:text-sm"
              >
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-400" />
                <span>{lim}</span>
              </li>
            ))}
          </ul>
        </GlassCard>

        {/* Future Work */}
        <GlassCard className="p-6">
          <div className="flex items-center gap-2.5 border-b border-white/[0.07] pb-3.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#22D3EE]/35 bg-[#22D3EE]/15 text-[#67E8F9]">
              <Rocket className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">Future Work (V4 Roadmap)</h2>
              <p className="text-xs text-[#94A3B8]">Planned improvements</p>
            </div>
          </div>
          <ul className="mt-4 space-y-3">
            {info.futureWork.map((fw, idx) => (
              <li
                key={idx}
                className="flex items-start gap-2.5 text-xs leading-relaxed text-[#CBD5E1] sm:text-sm"
              >
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#22D3EE]" />
                <span>{fw}</span>
              </li>
            ))}
          </ul>
        </GlassCard>
      </div>
    </div>
  );
}
