import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  BarChart3,
  BookOpen,
  Command,
  FlaskConical,
  FolderTree,
  LayoutDashboard,
  Radio,
  Search,
  Settings,
  Sparkles,
} from 'lucide-react';
import { useSettings } from '../../context/SettingsContext';
import type { ApiMode, HierarchyNode, NavPageId } from '../../types/stair';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (page: NavPageId, queryContext?: string) => void;
  leaves: HierarchyNode[];
}

interface PaletteItem {
  id: string;
  group: 'Navigation' | 'Quick Actions' | 'Textbook Sections';
  title: string;
  subtitle: string;
  alias?: string | null;
  icon: typeof LayoutDashboard;
  run: () => void;
}

const PAGE_ITEMS: { id: NavPageId; title: string; subtitle: string; icon: typeof LayoutDashboard }[] = [
  { id: 'overview', title: 'Overview Dashboard', subtitle: 'KPI telemetry, V3→V5 progression & architecture', icon: LayoutDashboard },
  { id: 'playground', title: 'Retrieval Playground', subtitle: 'Ask textbook queries · Compare STAIR vs BM25 vs Flat RAG', icon: Sparkles },
  { id: 'explorer', title: 'Knowledge Explorer', subtitle: 'Browse 1,037 ToC nodes & upload custom PDF textbooks', icon: FolderTree },
  { id: 'evaluation', title: 'Model Evaluation', subtitle: 'V3, V4 LoRA & V5 Hybrid RRF vs Flat Dense RAG benchmarks', icon: BarChart3 },
  { id: 'data-quality', title: 'Data Quality Lab', subtitle: '105→0 duplicate group elimination & diff reconstruction', icon: FlaskConical },
  { id: 'project-info', title: 'Project Information', subtitle: 'Research dossier, LoRA hyperparameters & roadmap', icon: BookOpen },
  { id: 'settings', title: 'Settings', subtitle: 'Operating modes (Demo / Mock / Live Colab) & FastAPI routes', icon: Settings },
];

export function CommandPalette({ open, onClose, onNavigate, leaves }: CommandPaletteProps) {
  const { settings, updateSettings } = useSettings();
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActiveIndex(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const items = useMemo<PaletteItem[]>(() => {
    const q = query.trim().toLowerCase();

    const modeAction = (mode: ApiMode, label: string): PaletteItem => ({
      id: `mode-${mode}`,
      group: 'Quick Actions',
      title: `Switch to ${label}`,
      subtitle: settings.apiMode === mode ? 'Currently active operating mode' : 'Change active API provider cleanly',
      icon: Radio,
      run: () => {
        updateSettings({ apiMode: mode });
        onClose();
      },
    });

    const quickActions: PaletteItem[] = [
      modeAction('server', 'LIVE SERVER Mode (Self-Hosted)'),
      modeAction('mock', 'MOCK BACKEND Mode'),
      modeAction('demo', 'DEMO Mode'),
      modeAction('live', 'LIVE COLAB Mode (Optional)'),
      {
        id: 'ask-deriv',
        group: 'Quick Actions',
        title: 'Query: "How is the derivative of a scalar function defined?"',
        subtitle: 'Open in Retrieval Playground with BM25 & Flat RAG comparison',
        alias: 'Bi',
        icon: Sparkles,
        run: () => {
          onNavigate('playground', 'How is the derivative of a scalar function defined?');
          onClose();
        },
      },
    ];

    const navItems: PaletteItem[] = PAGE_ITEMS.map((p) => ({
      id: `page-${p.id}`,
      group: 'Navigation',
      title: p.title,
      subtitle: p.subtitle,
      icon: p.icon,
      run: () => {
        onNavigate(p.id);
        onClose();
      },
    }));

    const sectionSource = q
      ? leaves.filter(
          (sec) =>
            sec.title.toLowerCase().includes(q) ||
            (sec.alias && sec.alias.toLowerCase() === q) ||
            (sec.sectionId && sec.sectionId.toLowerCase().includes(q)) ||
            sec.chapterTitle.toLowerCase().includes(q)
        )
      : leaves.slice(0, 5);

    const sectionItems: PaletteItem[] = sectionSource.slice(0, 8).map((sec) => ({
      id: `sec-${sec.treeKey}`,
      group: 'Textbook Sections',
      title: sec.title,
      subtitle: `${sec.chapterTitle}${sec.page !== null ? ` · p.${sec.page}${sec.endPage && sec.endPage > sec.page ? `–${sec.endPage}` : ''}` : ''}`,
      alias: sec.alias,
      icon: BookOpen,
      run: () => {
        onNavigate('explorer', sec.title);
        onClose();
      },
    }));

    const combined = [...navItems, ...quickActions, ...sectionItems];
    if (!q) return [...navItems.slice(0, 5), ...quickActions.slice(0, 3), ...sectionItems.slice(0, 4)];

    return combined.filter(
      (item) =>
        item.title.toLowerCase().includes(q) ||
        item.subtitle.toLowerCase().includes(q) ||
        (item.alias && item.alias.toLowerCase().includes(q))
    );
  }, [query, leaves, onNavigate, onClose, settings.apiMode, updateSettings]);

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActiveIndex((idx) => (items.length > 0 ? (idx + 1) % items.length : 0));
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActiveIndex((idx) => (items.length > 0 ? (idx - 1 + items.length) % items.length : 0));
      } else if (e.key === 'Enter' && items[activeIndex]) {
        e.preventDefault();
        items[activeIndex].run();
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, items, activeIndex, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 px-4 pt-20 backdrop-blur-md"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Global Command Palette"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="glass-card w-full max-w-2xl overflow-hidden rounded-2xl border border-[#8B5CF6]/35 shadow-2xl animate-page-enter"
      >
        <div className="flex items-center gap-3 border-b border-white/[0.08] px-4 py-3.5">
          <Search className="h-4 w-4 shrink-0 text-[#22D3EE]" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump to workspace page, search 777+ textbook sections, or switch mode..."
            className="w-full bg-transparent text-sm text-[#F8FAFC] placeholder-[#64748B] focus:outline-none"
          />
          <kbd className="rounded-md border border-white/15 bg-white/[0.05] px-2 py-0.5 font-mono text-[10px] text-[#94A3B8]">
            ESC
          </kbd>
        </div>

        <div className="max-h-96 overflow-y-auto p-2">
          {items.length === 0 ? (
            <div className="px-4 py-10 text-center text-xs text-[#94A3B8]">
              No matching pages, actions, or sections found for &ldquo;{query}&rdquo;.
            </div>
          ) : (
            <div className="space-y-1">
              {items.map((item, idx) => {
                const Icon = item.icon;
                const isActive = idx === activeIndex;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onMouseEnter={() => setActiveIndex(idx)}
                    onClick={item.run}
                    className={`flex w-full cursor-pointer items-center justify-between gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${
                      isActive
                        ? 'bg-gradient-to-r from-[#8B5CF6]/25 to-[#3B82F6]/15 text-white ring-1 ring-[#8B5CF6]/40'
                        : 'text-[#CBD5E1] hover:bg-white/[0.04]'
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-3">
                      <div
                        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border ${
                          isActive
                            ? 'border-[#22D3EE]/40 bg-[#22D3EE]/15 text-[#67E8F9]'
                            : 'border-white/[0.08] bg-white/[0.03] text-[#94A3B8]'
                        }`}
                      >
                        <Icon className="h-4 w-4" />
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <p className="truncate text-xs font-semibold sm:text-sm">{item.title}</p>
                          <span className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-[#94A3B8]">
                            {item.group}
                          </span>
                        </div>
                        <p className="truncate text-[11px] text-[#94A3B8]">{item.subtitle}</p>
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      {item.alias && (
                        <span className="rounded-md border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#C4B5FD]">
                          {item.alias}
                        </span>
                      )}
                      {isActive && <ArrowRight className="h-3.5 w-3.5 text-[#22D3EE]" />}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-white/[0.07] bg-[#0D1222]/85 px-4 py-2 text-[11px] text-[#64748B]">
          <span className="inline-flex items-center gap-1.5">
            <Command className="h-3 w-3 text-[#8B5CF6]" />
            <span>Use ↑ ↓ to navigate · Enter to open</span>
          </span>
          <span className="font-mono text-[#94A3B8]">{leaves.length.toLocaleString()} indexed sections</span>
        </div>
      </div>
    </div>
  );
}
