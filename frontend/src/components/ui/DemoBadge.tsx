import { Sparkles, Radio } from 'lucide-react';

interface DemoBadgeProps {
  label?: string;
  variant?: 'demo' | 'live' | 'verified';
  className?: string;
}

export function DemoBadge({
  label = 'Demo Data',
  variant = 'demo',
  className = '',
}: DemoBadgeProps) {
  const styles =
    variant === 'verified'
      ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
      : variant === 'live'
      ? 'border-[#22D3EE]/35 bg-[#22D3EE]/10 text-[#22D3EE]'
      : 'border-amber-400/35 bg-amber-400/10 text-amber-200';

  const Icon = variant === 'live' ? Radio : Sparkles;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tracking-wide ${styles} ${className}`}
    >
      <Icon className="h-3 w-3 shrink-0" />
      <span>{label}</span>
    </span>
  );
}
