import {
  BarChart3,
  BookOpen,
  ChevronLeft,
  ChevronRight,
  FlaskConical,
  FolderTree,
  LayoutDashboard,
  Settings,
  Sparkles,
  X,
} from 'lucide-react';
import { useSettings } from '../../context/SettingsContext';
import type { NavPageId } from '../../types/stair';
import { StairLogo } from './StairLogo';

export interface NavItemConfig {
  id: NavPageId;
  label: string;
  icon: typeof LayoutDashboard;
  badge?: string;
}

export const NAV_ITEMS: NavItemConfig[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'playground', label: 'Retrieval Playground', icon: Sparkles },
  { id: 'explorer', label: 'Knowledge Explorer', icon: FolderTree },
  { id: 'evaluation', label: 'Model Evaluation', icon: BarChart3 },
  { id: 'data-quality', label: 'Data Quality Lab', icon: FlaskConical, badge: '0 Dup' },
  { id: 'project-info', label: 'Project Information', icon: BookOpen },
  { id: 'settings', label: 'Settings', icon: Settings },
];

interface SidebarProps {
  activePage: NavPageId;
  onSelectPage: (page: NavPageId) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({
  activePage,
  onSelectPage,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const { settings } = useSettings();
  const handleSelect = (page: NavPageId) => {
    onSelectPage(page);
    onCloseMobile();
  };

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/65 backdrop-blur-sm lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex flex-col border-r border-white/[0.08] bg-[#0D1222]/95 backdrop-blur-xl transition-all duration-200 lg:static ${
          collapsed ? 'lg:w-20' : 'lg:w-64'
        } ${mobileOpen ? 'w-64 translate-x-0' : '-translate-x-full lg:translate-x-0'}`}
      >
        {/* Brand Header */}
        <div className="flex h-16 items-center justify-between border-b border-white/[0.07] px-4">
          <StairLogo compact={collapsed} />
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="cursor-pointer rounded-lg p-1.5 text-[#94A3B8] transition-colors hover:bg-white/[0.06] hover:text-white lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="hidden cursor-pointer rounded-lg border border-white/[0.08] bg-white/[0.03] p-1.5 text-[#94A3B8] transition-colors hover:border-[#8B5CF6]/40 hover:text-white lg:inline-flex"
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="flex-1 space-y-1.5 overflow-y-auto px-3 py-4" aria-label="Primary Navigation">
          {!collapsed && (
            <p className="px-3 pb-1 text-[10px] font-semibold uppercase tracking-widest text-[#64748B]">
              Research Workspace
            </p>
          )}
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                title={collapsed ? item.label : undefined}
                aria-current={isActive ? 'page' : undefined}
                className={`group relative flex w-full cursor-pointer items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm font-medium transition-all duration-200 ${
                  isActive
                    ? 'border border-[#8B5CF6]/40 bg-gradient-to-r from-[#8B5CF6]/20 via-[#3B82F6]/15 to-transparent text-white shadow-glow-primary'
                    : 'border border-transparent text-[#94A3B8] hover:border-white/[0.07] hover:bg-white/[0.04] hover:text-[#F8FAFC]'
                } ${collapsed ? 'justify-center px-2' : ''}`}
              >
                {isActive && (
                  <span className="absolute left-0 top-2 bottom-2 w-1 rounded-r-full bg-gradient-to-b from-[#8B5CF6] to-[#22D3EE]" />
                )}
                <Icon
                  className={`h-[18px] w-[18px] shrink-0 transition-colors ${
                    isActive ? 'text-[#22D3EE]' : 'text-[#94A3B8] group-hover:text-[#C4B5FD]'
                  }`}
                />
                {!collapsed && (
                  <>
                    <span className="flex-1 truncate">{item.label}</span>
                    {item.id === 'playground' ? (
                      <span
                        className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                          settings.apiMode === 'server'
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : settings.apiMode === 'live'
                            ? 'bg-[#22D3EE]/20 text-[#67E8F9]'
                            : settings.apiMode === 'mock'
                            ? 'bg-[#8B5CF6]/20 text-[#DDD6FE]'
                            : 'bg-amber-400/15 text-amber-200'
                        }`}
                      >
                        {settings.apiMode === 'server' ? 'live' : settings.apiMode}
                      </span>
                    ) : (
                      item.badge && (
                        <span className="rounded-md bg-[#22D3EE]/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#67E8F9]">
                          {item.badge}
                        </span>
                      )
                    )}
                  </>
                )}
              </button>
            );
          })}
        </nav>

        {/* Bottom Status Capsule */}
        <div className="border-t border-white/[0.07] p-3">
          {collapsed ? (
            <div
              title="STAIR V5 Hybrid · Qwen2.5-0.5B LoRA Ready"
              className="mx-auto flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10"
            >
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
            </div>
          ) : (
            <div className="rounded-xl border border-white/[0.08] bg-[#11182B]/70 p-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-[#F8FAFC]">STAIR V5 Hybrid</span>
                <span className="inline-flex items-center gap-1 text-[10px] font-medium text-emerald-300">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  Ready
                </span>
              </div>
              <p className="mt-1 font-mono text-[10px] text-[#94A3B8]">
                Rank 16 · Alpha 32 · Top-20 Shortlist
              </p>
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
