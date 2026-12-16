import { useEffect, useState } from 'react';
import type { LucideIcon } from 'lucide-react';
import { GlassCard } from './GlassCard';

interface StatCardProps {
  label: string;
  value: string;
  sublabel?: string;
  icon: LucideIcon;
  accent?: 'purple' | 'blue' | 'cyan' | 'emerald' | 'amber';
  badge?: string;
  animate?: boolean;
}

const ACCENT_MAP: Record<
  NonNullable<StatCardProps['accent']>,
  { iconBox: string; bar: string; glow: 'purple' | 'blue' | 'cyan' }
> = {
  purple: {
    iconBox: 'border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-[#C4B5FD]',
    bar: 'from-[#8B5CF6] to-[#3B82F6]',
    glow: 'purple',
  },
  blue: {
    iconBox: 'border-[#3B82F6]/35 bg-[#3B82F6]/15 text-[#93C5FD]',
    bar: 'from-[#3B82F6] to-[#22D3EE]',
    glow: 'blue',
  },
  cyan: {
    iconBox: 'border-[#22D3EE]/35 bg-[#22D3EE]/15 text-[#67E8F9]',
    bar: 'from-[#22D3EE] to-[#3B82F6]',
    glow: 'cyan',
  },
  emerald: {
    iconBox: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-300',
    bar: 'from-emerald-400 to-[#22D3EE]',
    glow: 'cyan',
  },
  amber: {
    iconBox: 'border-amber-400/35 bg-amber-400/15 text-amber-300',
    bar: 'from-amber-400 to-[#8B5CF6]',
    glow: 'purple',
  },
};

function useAnimatedValue(rawValue: string, enabled: boolean): string {
  const [displayValue, setDisplayValue] = useState(rawValue);

  useEffect(() => {
    if (!enabled) {
      setDisplayValue(rawValue);
      return;
    }

    if (typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setDisplayValue(rawValue);
      return;
    }

    // Match integer/comma numbers (e.g. "1,037") or fraction ("50/50") or percentage/decimal ("50.45%", "1.937s")
    const fractionMatch = rawValue.match(/^(\d+)\s*\/\s*(\d+)$/);
    const numMatch = rawValue.match(/^([\d,]+(?:\.\d+)?)(.*)$/);

    if (!fractionMatch && !numMatch) {
      setDisplayValue(rawValue);
      return;
    }

    const durationMs = 680;
    const start = performance.now();
    let frameId = 0;

    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - progress, 3);

      if (fractionMatch) {
        const targetNum = parseInt(fractionMatch[1], 10);
        const denom = fractionMatch[2];
        const current = Math.round(targetNum * eased);
        setDisplayValue(`${current}/${denom}`);
      } else if (numMatch) {
        const rawNumStr = numMatch[1].replace(/,/g, '');
        const suffix = numMatch[2] ?? '';
        const target = parseFloat(rawNumStr);
        const decimals = rawNumStr.includes('.') ? rawNumStr.split('.')[1].length : 0;
        const current = target * eased;
        const formatted =
          decimals > 0
            ? current.toFixed(decimals)
            : Math.round(current).toLocaleString();
        setDisplayValue(`${formatted}${suffix}`);
      }

      if (progress < 1) {
        frameId = requestAnimationFrame(tick);
      } else {
        setDisplayValue(rawValue);
      }
    };

    frameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameId);
  }, [rawValue, enabled]);

  return displayValue;
}

export function StatCard({
  label,
  value,
  sublabel,
  icon: Icon,
  accent = 'purple',
  badge,
  animate = true,
}: StatCardProps) {
  const theme = ACCENT_MAP[accent];
  const animatedValue = useAnimatedValue(value, animate);

  return (
    <GlassCard hoverable glow={theme.glow} className="group relative overflow-hidden p-5">
      <div className={`absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r ${theme.bar} opacity-85 transition-opacity group-hover:opacity-100`} />
      <div
        className={`pointer-events-none absolute -top-10 -right-10 h-28 w-28 rounded-full bg-gradient-to-br ${theme.bar} opacity-[0.07] blur-2xl transition-opacity duration-300 group-hover:opacity-[0.15]`}
      />
      <div className="relative flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">{label}</p>
          <p className="mt-2 font-mono text-2xl font-bold tracking-tight text-[#F8FAFC] tabular-nums sm:text-3xl">
            {animatedValue}
          </p>
        </div>
        <div
          className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border transition-transform duration-300 group-hover:scale-105 ${theme.iconBox}`}
        >
          <Icon className="h-5 w-5" />
        </div>
      </div>
      {(sublabel || badge) && (
        <div className="relative mt-3 flex items-center justify-between gap-2 border-t border-white/[0.06] pt-2.5">
          {sublabel ? (
            <p className="truncate text-xs text-[#94A3B8]" title={sublabel}>
              {sublabel}
            </p>
          ) : (
            <span />
          )}
          {badge && (
            <span className="shrink-0 rounded-md border border-white/[0.08] bg-white/[0.05] px-2 py-0.5 font-mono text-[10px] font-medium text-[#CBD5E1]">
              {badge}
            </span>
          )}
        </div>
      )}
    </GlassCard>
  );
}
