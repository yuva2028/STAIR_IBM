export function StairLogo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-3">
      <div className="relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-[#8B5CF6]/40 bg-gradient-to-br from-[#8B5CF6]/25 via-[#3B82F6]/20 to-[#22D3EE]/20 shadow-glow-primary">
        <svg
          viewBox="0 0 28 28"
          className="h-5 w-5"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M4 20h6v-5h6v-5h8"
            stroke="url(#stairGrad)"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="4" cy="20" r="2" fill="#8B5CF6" />
          <circle cx="10" cy="15" r="2" fill="#3B82F6" />
          <circle cx="16" cy="10" r="2" fill="#22D3EE" />
          <circle cx="24" cy="10" r="2.2" fill="#F8FAFC" />
          <defs>
            <linearGradient id="stairGrad" x1="4" y1="20" x2="24" y2="10" gradientUnits="userSpaceOnUse">
              <stop stopColor="#8B5CF6" />
              <stop offset="0.55" stopColor="#3B82F6" />
              <stop offset="1" stopColor="#22D3EE" />
            </linearGradient>
          </defs>
        </svg>
      </div>
      {!compact && (
        <div className="min-w-0 leading-tight">
          <div className="flex items-center gap-1.5">
            <span className="text-sm font-extrabold tracking-tight text-[#F8FAFC]">STAIR</span>
            <span className="rounded-md border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#C4B5FD]">
              V4
            </span>
          </div>
          <p className="truncate text-[10px] font-medium tracking-wide text-[#94A3B8]">
            Structure-Aware Retrieval
          </p>
        </div>
      )}
    </div>
  );
}
