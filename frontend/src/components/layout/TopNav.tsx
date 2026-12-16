import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bell,
  CheckCircle2,
  FlaskConical,
  Menu,
  Search,
  Sparkles,
  User,
} from 'lucide-react';
import { useSettings } from '../../context/SettingsContext';
import { loadCompleteHierarchyDataset, SAMPLE_KNOWLEDGE_DATA } from '../../data/knowledgeData';
import type { HierarchyNode, NavPageId } from '../../types/stair';
import { CommandPalette } from './CommandPalette';
import { StairLogo } from './StairLogo';

interface TopNavProps {
  activePage: NavPageId;
  onNavigate: (page: NavPageId, searchContext?: string) => void;
  onOpenMobileMenu: () => void;
}

interface SearchHit {
  id: string;
  title: string;
  subtitle: string;
  alias?: string | null;
  page: NavPageId;
  queryText?: string;
}

function flattenLeaves(nodes: HierarchyNode[]): HierarchyNode[] {
  const out: HierarchyNode[] = [];
  for (const n of nodes) {
    if (n.isLeaf) out.push(n);
    if (n.children.length > 0) {
      out.push(...flattenLeaves(n.children));
    }
  }
  return out;
}

const NOTIFICATIONS = [
  {
    id: 'n1',
    title: 'STAIR V5 Hybrid: 70.87% vs 20.46% Flat RAG',
    detail: '97.70% Top-20 shortlist recall across 738 held-out questions using BM25 + MiniLM RRF.',
    icon: CheckCircle2,
    tone: 'text-emerald-300',
    page: 'evaluation' as NavPageId,
  },
  {
    id: 'n2',
    title: 'Data Quality Lab: 105 → 0 Duplicate Groups',
    detail: '650/777 sections boundary-reconstructed with 628,914 sibling chars removed.',
    icon: FlaskConical,
    tone: 'text-[#22D3EE]',
    page: 'data-quality' as NavPageId,
  },
  {
    id: 'n3',
    title: 'STAIR V4 LoRA: 53.02% Recall@1 (100% Valid)',
    detail: '19.6× Recall@1 jump over V3 (2.7%) at 0.537s Colab T4 latency.',
    icon: AlertTriangle,
    tone: 'text-amber-300',
    page: 'evaluation' as NavPageId,
  },
];

export function TopNav({ activePage, onNavigate, onOpenMobileMenu }: TopNavProps) {
  const { settings } = useSettings();
  const [searchQuery, setSearchQuery] = useState('');
  const [searchFocused, setSearchFocused] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [unreadAlerts, setUnreadAlerts] = useState(true);
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [allLeaves, setAllLeaves] = useState<HierarchyNode[]>(() =>
    flattenLeaves(SAMPLE_KNOWLEDGE_DATA.children)
  );

  const searchRef = useRef<HTMLDivElement>(null);
  const notifRef = useRef<HTMLDivElement>(null);
  const profileRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let active = true;
    void loadCompleteHierarchyDataset().then(({ dataset }) => {
      if (active) {
        setAllLeaves(flattenLeaves(dataset.children));
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const searchHits = useMemo<SearchHit[]>(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];

    const pageCandidates: SearchHit[] = [
      { id: 'pg-ov', title: 'Overview Dashboard', subtitle: 'Pipeline, KPIs & Model Card', page: 'overview' },
      { id: 'pg-pl', title: 'Retrieval Playground', subtitle: 'Interactive Question Answering (Demo)', page: 'playground' },
      { id: 'pg-ex', title: 'Knowledge Explorer', subtitle: 'Dive into Deep Learning ToC Hierarchy', page: 'explorer' },
      { id: 'pg-ev', title: 'Model Evaluation', subtitle: 'Recall@1 (2.7%), Zero-Shot vs Fine-Tuned', page: 'evaluation' },
      { id: 'pg-dq', title: 'Data Quality Lab', subtitle: '146 Multi-Section Pages & 4 Validated Reconstructions', page: 'data-quality' },
      { id: 'pg-pi', title: 'Project Information', subtitle: 'Architecture, Limitations & Future Work', page: 'project-info' },
      { id: 'pg-st', title: 'Settings', subtitle: 'API Mode & FastAPI Configuration', page: 'settings' },
    ];

    const pageHits = pageCandidates.filter(
      (item) => item.title.toLowerCase().includes(q) || item.subtitle.toLowerCase().includes(q)
    );

    const sectionHits: SearchHit[] = allLeaves
      .filter(
        (sec) =>
          sec.title.toLowerCase().includes(q) ||
          (sec.alias && sec.alias.toLowerCase() === q) ||
          (sec.sectionId && sec.sectionId.toLowerCase().includes(q)) ||
          sec.chapterTitle.toLowerCase().includes(q)
      )
      .slice(0, 6)
      .map((sec) => ({
        id: sec.treeKey,
        title: sec.title,
        subtitle: `${sec.chapterTitle}${sec.page !== null ? ` · p. ${sec.page}${sec.endPage && sec.endPage > sec.page ? `–${sec.endPage}` : ''}` : ''}`,
        alias: sec.alias,
        page: 'explorer',
        queryText: sec.title,
      }));

    return [...pageHits.slice(0, 3), ...sectionHits].slice(0, 7);
  }, [searchQuery, allLeaves]);

  useEffect(() => {
    function handleOutsideClick(e: MouseEvent) {
      const target = e.target as Node;
      if (searchRef.current && !searchRef.current.contains(target)) {
        setSearchFocused(false);
      }
      if (notifRef.current && !notifRef.current.contains(target)) {
        setNotifOpen(false);
      }
      if (profileRef.current && !profileRef.current.contains(target)) {
        setProfileOpen(false);
      }
    }
    document.addEventListener('mousedown', handleOutsideClick);
    return () => document.removeEventListener('mousedown', handleOutsideClick);
  }, []);

  useEffect(() => {
    function handleShortcut(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      }
    }
    window.addEventListener('keydown', handleShortcut);
    return () => window.removeEventListener('keydown', handleShortcut);
  }, []);

  const modeMeta =
    settings.apiMode === 'server'
      ? {
          label: 'LIVE SERVER · Direct Retrieval',
          dot: 'bg-emerald-400 animate-pulse',
          pill: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/15',
        }
      : settings.apiMode === 'live'
      ? {
          label: 'LIVE COLAB MODE · FastAPI Proxy',
          dot: 'bg-[#22D3EE] animate-pulse',
          pill: 'border-[#22D3EE]/40 bg-[#22D3EE]/10 text-[#67E8F9] hover:bg-[#22D3EE]/15',
        }
      : settings.apiMode === 'mock'
      ? {
          label: 'MOCK BACKEND MODE · FastAPI',
          dot: 'bg-[#8B5CF6] animate-pulse',
          pill: 'border-[#8B5CF6]/40 bg-[#8B5CF6]/15 text-[#DDD6FE] hover:bg-[#8B5CF6]/20',
        }
      : {
          label: 'DEMO MODE · Local Data',
          dot: 'bg-amber-400 animate-pulse',
          pill: 'border-amber-400/35 bg-amber-400/10 text-amber-200 hover:bg-amber-400/15',
        };

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-white/[0.08] bg-[#080B16]/85 px-4 backdrop-blur-xl sm:px-6">
      {/* Left: Mobile Menu + Compact Logo + Status Pill */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="cursor-pointer rounded-xl border border-white/[0.08] bg-white/[0.04] p-2 text-[#CBD5E1] transition-colors hover:bg-white/[0.08] lg:hidden"
        >
          <Menu className="h-5 w-5" />
        </button>

        <div className="lg:hidden">
          <StairLogo />
        </div>

        <button
          type="button"
          onClick={() => onNavigate('settings')}
          title="Configure operating mode in Settings"
          className={`hidden cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors sm:inline-flex ${modeMeta.pill}`}
        >
          <span className={`h-2 w-2 rounded-full ${modeMeta.dot}`} />
          <span>{modeMeta.label}</span>
        </button>
      </div>

      {/* Center/Right: Global Search + Notifications + Profile */}
      <div className="flex flex-1 items-center justify-end gap-2.5 sm:gap-3">
        {/* Global Search + Cmd+K Trigger */}
        <div ref={searchRef} className="relative w-full max-w-xs md:max-w-sm">
          <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#94A3B8]" />
          <input
            type="search"
            value={searchQuery}
            onFocus={() => setSearchFocused(true)}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setSearchFocused(true);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && searchQuery.trim()) {
                e.preventDefault();
                onNavigate('playground', searchQuery.trim());
                setSearchFocused(false);
                setSearchQuery('');
              }
            }}
            placeholder="Ask a question or search sections (Enter to retrieve)..."
            aria-label="Ask question or search sections, aliases, or dashboard pages"
            className="w-full rounded-xl border border-white/[0.09] bg-[#11182B]/80 py-2 pr-14 pl-9 text-xs text-[#F8FAFC] placeholder-[#64748B] transition-colors focus:border-[#8B5CF6]/60 focus:bg-[#11182B] focus:outline-none sm:text-sm"
          />
          <button
            type="button"
            onClick={() => setPaletteOpen(true)}
            title="Open Command Palette (Ctrl+K / Cmd+K)"
            className="absolute top-1/2 right-2 -translate-y-1/2 cursor-pointer rounded-md border border-white/[0.12] bg-white/[0.05] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#94A3B8] transition-colors hover:border-[#8B5CF6]/50 hover:text-white"
          >
            ⌘K
          </button>

          {searchFocused && searchQuery.trim().length > 0 && (
            <div className="glass-card absolute right-0 left-0 z-50 mt-2 overflow-hidden rounded-xl border border-white/[0.12] p-1.5 shadow-2xl">
              <button
                type="button"
                onClick={() => {
                  onNavigate('playground', searchQuery.trim());
                  setSearchFocused(false);
                  setSearchQuery('');
                }}
                className="mb-1 flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg bg-gradient-to-r from-[#8B5CF6]/20 to-[#22D3EE]/15 px-3 py-2 text-left transition-colors hover:from-[#8B5CF6]/30 hover:to-[#22D3EE]/25"
              >
                <div className="min-w-0">
                  <p className="truncate text-xs font-bold text-[#67E8F9]">
                    Retrieve Answer: &ldquo;{searchQuery.trim()}&rdquo;
                  </p>
                  <p className="truncate text-[10px] text-[#CBD5E1]">
                    Query live STAIR server directly for section, citation &amp; answer
                  </p>
                </div>
                <span className="shrink-0 rounded border border-[#22D3EE]/40 bg-[#22D3EE]/15 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[#67E8F9]">
                  ENTER
                </span>
              </button>
              {searchHits.length === 0 ? (
                <div className="px-3 py-4 text-center text-xs text-[#94A3B8]">
                  No matching sections or views for &ldquo;{searchQuery}&rdquo;
                </div>
              ) : (
                <div className="space-y-0.5">
                  {searchHits.map((hit) => (
                    <button
                      key={hit.id}
                      type="button"
                      onClick={() => {
                        onNavigate(hit.page, hit.queryText);
                        setSearchFocused(false);
                        setSearchQuery('');
                      }}
                      className="flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-3 py-2 text-left transition-colors hover:bg-white/[0.07]"
                    >
                      <div className="min-w-0">
                        <p className="truncate text-xs font-semibold text-[#F8FAFC]">{hit.title}</p>
                        <p className="truncate text-[11px] text-[#94A3B8]">{hit.subtitle}</p>
                      </div>
                      {hit.alias && (
                        <span className="shrink-0 rounded-md border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#C4B5FD]">
                          {hit.alias}
                        </span>
                      )}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Notifications */}
        <div ref={notifRef} className="relative">
          <button
            type="button"
            onClick={() => {
              setNotifOpen((o) => !o);
              setProfileOpen(false);
            }}
            aria-label="Project notifications and investigation alerts"
            className="relative flex h-10 w-10 cursor-pointer items-center justify-center rounded-xl border border-white/[0.09] bg-[#11182B]/80 text-[#CBD5E1] transition-colors hover:border-[#8B5CF6]/40 hover:text-white"
          >
            <Bell className="h-4 w-4" />
            {unreadAlerts && (
              <span className="absolute top-2 right-2 h-2 w-2 rounded-full bg-[#22D3EE] ring-2 ring-[#080B16]" />
            )}
          </button>

          {notifOpen && (
            <div className="glass-card absolute right-0 z-50 mt-2 w-80 rounded-2xl border border-white/[0.12] p-3 shadow-2xl">
              <div className="flex items-center justify-between border-b border-white/[0.07] pb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-[#F8FAFC]">
                  STAIR Research Feed
                </span>
                <button
                  type="button"
                  onClick={() => setUnreadAlerts(false)}
                  className="cursor-pointer rounded-full bg-[#8B5CF6]/20 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#C4B5FD] hover:bg-[#8B5CF6]/30"
                >
                  {unreadAlerts ? 'Mark read' : 'All read'}
                </button>
              </div>
              <div className="mt-2 space-y-1.5">
                {NOTIFICATIONS.map((n) => {
                  const Icon = n.icon;
                  return (
                    <button
                      key={n.id}
                      type="button"
                      onClick={() => {
                        onNavigate(n.page);
                        setNotifOpen(false);
                      }}
                      className="flex w-full cursor-pointer items-start gap-2.5 rounded-xl p-2 text-left transition-colors hover:bg-white/[0.06]"
                    >
                      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${n.tone}`} />
                      <div className="min-w-0">
                        <p className="text-xs font-semibold text-[#F8FAFC]">{n.title}</p>
                        <p className="mt-0.5 text-[11px] leading-snug text-[#94A3B8]">{n.detail}</p>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* User Profile Placeholder */}
        <div ref={profileRef} className="relative">
          <button
            type="button"
            onClick={() => {
              setProfileOpen((o) => !o);
              setNotifOpen(false);
            }}
            aria-label="Researcher profile"
            className="flex cursor-pointer items-center gap-2.5 rounded-xl border border-white/[0.09] bg-[#11182B]/80 px-2.5 py-1.5 transition-colors hover:border-[#8B5CF6]/40"
          >
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-[#8B5CF6] to-[#3B82F6] text-white">
              <User className="h-4 w-4" />
            </div>
            <div className="hidden text-left md:block">
              <p className="text-xs font-semibold leading-none text-[#F8FAFC]">Research Lead</p>
              <p className="mt-1 font-mono text-[10px] leading-none text-[#94A3B8]">
                {activePage === 'playground' ? settings.apiMode.toUpperCase() : 'STAIR V5'}
              </p>
            </div>
          </button>

          {profileOpen && (
            <div className="glass-card absolute right-0 z-50 mt-2 w-64 rounded-2xl border border-white/[0.12] p-3.5 shadow-2xl">
              <div className="flex items-center gap-3 border-b border-white/[0.07] pb-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-[#8B5CF6] to-[#22D3EE] text-white">
                  <Sparkles className="h-5 w-5" />
                </div>
                <div>
                  <p className="text-sm font-bold text-[#F8FAFC]">STAIR Researcher</p>
                  <p className="text-xs text-[#94A3B8]">Structure-Aware RAG Lab</p>
                </div>
              </div>
              <div className="mt-2.5 space-y-1.5 text-xs text-[#94A3B8]">
                <div className="flex justify-between">
                  <span>Environment</span>
                  <span className="font-mono text-[#F8FAFC]">Railway · Self-Hosted</span>
                </div>
                <div className="flex justify-between">
                  <span>Corpus</span>
                  <span className="font-mono text-[#F8FAFC]">D2L (1,017 pp)</span>
                </div>
                <div className="flex justify-between">
                  <span>Backbone</span>
                  <span className="font-mono text-[#C4B5FD]">Qwen2.5-0.5B</span>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  onNavigate('project-info');
                  setProfileOpen(false);
                }}
                className="mt-3 w-full cursor-pointer rounded-xl border border-white/10 bg-white/[0.05] py-1.5 text-xs font-semibold text-[#F8FAFC] transition-colors hover:bg-white/[0.1]"
              >
                View Project Info
              </button>
            </div>
          )}
        </div>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={onNavigate}
        leaves={allLeaves}
      />
    </header>
  );
}
