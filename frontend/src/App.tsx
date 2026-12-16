import { useState } from 'react';
import { Sidebar } from './components/layout/Sidebar';
import { TopNav } from './components/layout/TopNav';
import { SettingsProvider } from './context/SettingsContext';
import { DataQualityLabPage } from './pages/DataQualityLabPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { ExplorerPage } from './pages/ExplorerPage';
import { OverviewPage } from './pages/OverviewPage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import { ProjectInfoPage } from './pages/ProjectInfoPage';
import { SettingsPage } from './pages/SettingsPage';
import type { NavPageId } from './types/stair';

function DashboardShell() {
  const [activePage, setActivePage] = useState<NavPageId>('overview');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [explorerSearchContext, setExplorerSearchContext] = useState('');
  const [playgroundAutoQuery, setPlaygroundAutoQuery] = useState<{ question: string; seq: number } | undefined>(undefined);

  const handleNavigate = (page: NavPageId, queryContext?: string) => {
    if (page === 'explorer' && queryContext !== undefined) {
      setExplorerSearchContext(queryContext);
    }
    if (page === 'playground' && queryContext !== undefined && queryContext.trim()) {
      setPlaygroundAutoQuery((prev) => ({
        question: queryContext.trim(),
        seq: (prev?.seq ?? 0) + 1,
      }));
    }
    setActivePage(page);
  };

  return (
    <div className="flex min-h-screen bg-[#080B16] text-[#F8FAFC]">
      <Sidebar
        activePage={activePage}
        onSelectPage={(p) => handleNavigate(p)}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopNav
          activePage={activePage}
          onNavigate={handleNavigate}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
        />

        <main className="grid-overlay flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div key={activePage} className="mx-auto max-w-7xl animate-page-enter">
            {activePage === 'overview' && <OverviewPage onNavigate={handleNavigate} />}
            {activePage === 'playground' && (
              <PlaygroundPage
                onNavigate={handleNavigate}
                autoQuery={playgroundAutoQuery}
              />
            )}
            {activePage === 'explorer' && (
              <ExplorerPage
                initialSearch={explorerSearchContext}
                onNavigate={handleNavigate}
              />
            )}
            {activePage === 'evaluation' && <EvaluationPage onNavigate={handleNavigate} />}
            {activePage === 'data-quality' && <DataQualityLabPage />}
            {activePage === 'project-info' && <ProjectInfoPage onNavigate={handleNavigate} />}
            {activePage === 'settings' && <SettingsPage />}
          </div>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <SettingsProvider>
      <DashboardShell />
    </SettingsProvider>
  );
}
