import { AlertTriangle, Inbox, RefreshCw } from 'lucide-react';
import { GlassCard } from './GlassCard';

export function LoadingState({ message = 'Loading STAIR V3 workspace data...' }: { message?: string }) {
  return (
    <GlassCard className="p-8">
      <div className="flex flex-col items-center justify-center gap-4 py-8 text-center">
        <div className="relative h-12 w-12">
          <div className="absolute inset-0 rounded-full border-2 border-[#8B5CF6]/20" />
          <div className="absolute inset-0 animate-spin rounded-full border-2 border-transparent border-t-[#8B5CF6] border-r-[#22D3EE]" />
        </div>
        <div>
          <p className="text-sm font-medium text-[#F8FAFC]">{message}</p>
          <p className="mt-1 text-xs text-[#94A3B8]">Synchronizing structured artifacts and metrics</p>
        </div>
      </div>
    </GlassCard>
  );
}

export function EmptyState({
  title,
  description,
  actionLabel,
  onAction,
}: {
  title: string;
  description: string;
  actionLabel?: string;
  onAction?: () => void;
}) {
  return (
    <GlassCard className="p-8">
      <div className="flex flex-col items-center justify-center gap-3 py-8 text-center">
        <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-white/10 bg-white/[0.04] text-[#94A3B8]">
          <Inbox className="h-6 w-6" />
        </div>
        <h3 className="text-base font-semibold text-[#F8FAFC]">{title}</h3>
        <p className="max-w-md text-sm text-[#94A3B8]">{description}</p>
        {actionLabel && onAction && (
          <button
            type="button"
            onClick={onAction}
            className="mt-2 cursor-pointer rounded-xl border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-4 py-2 text-xs font-semibold text-white transition-colors duration-200 hover:bg-[#8B5CF6]/25"
          >
            {actionLabel}
          </button>
        )}
      </div>
    </GlassCard>
  );
}

export function ErrorState({
  title = 'Failed to load data',
  message,
  onRetry,
  onFallbackToDemo,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
  onFallbackToDemo?: () => void;
}) {
  return (
    <GlassCard className="border-rose-500/30 p-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-rose-500/30 bg-rose-500/15 text-rose-300">
            <AlertTriangle className="h-5 w-5" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-rose-200">{title}</h3>
            <p className="mt-1 text-xs leading-relaxed text-[#94A3B8]">{message}</p>
          </div>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {onFallbackToDemo && (
            <button
              type="button"
              onClick={onFallbackToDemo}
              className="cursor-pointer rounded-xl border border-amber-400/35 bg-amber-400/10 px-3.5 py-2 text-xs font-semibold text-amber-200 transition-colors duration-200 hover:bg-amber-400/20"
            >
              Switch to Demo Mode
            </button>
          )}
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.06] px-3.5 py-2 text-xs font-semibold text-white transition-colors duration-200 hover:bg-white/[0.12]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          )}
        </div>
      </div>
    </GlassCard>
  );
}
