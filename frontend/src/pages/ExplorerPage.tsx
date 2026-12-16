import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  FileCode2,
  FileText,
  Filter,
  Folder,
  FolderOpen,
  GitBranch,
  Layers,
  RotateCcw,
  Search,
  Sparkles,
  Upload,
} from 'lucide-react';
import { DemoBadge } from '../components/ui/DemoBadge';
import { GlassCard } from '../components/ui/GlassCard';
import { EmptyState, ErrorState, LoadingState } from '../components/ui/StateViews';
import { useSettings } from '../context/SettingsContext';
import {
  countTreeNodes,
  importProjectJsonFiles,
  loadCompleteHierarchyDataset,
} from '../data/knowledgeData';
import { stairApi } from '../services/api';
import type { HierarchyNode, KnowledgeDataset, NavPageId, SectionContentPayload } from '../types/stair';

interface ExplorerPageProps {
  initialSearch?: string;
  onNavigate?: (page: NavPageId, queryContext?: string) => void;
}

function filterTree(
  nodes: HierarchyNode[],
  query: string,
  chapterFilter: string
): HierarchyNode[] {
  const q = query.trim().toLowerCase();

  const chapterScoped =
    chapterFilter === 'all'
      ? nodes
      : nodes.filter(
          (n) => n.chapterTitle === chapterFilter || n.title === chapterFilter
        );

  if (!q) return chapterScoped;

  const matched: HierarchyNode[] = [];
  for (const node of chapterScoped) {
    const selfMatches =
      node.title.toLowerCase().includes(q) ||
      node.chapterTitle.toLowerCase().includes(q) ||
      (node.alias && node.alias.toLowerCase().includes(q)) ||
      (node.sectionId && node.sectionId.toLowerCase().includes(q));

    const filteredChildren = filterTree(node.children, q, 'all');

    if (selfMatches || filteredChildren.length > 0) {
      matched.push({
        ...node,
        children:
          selfMatches && filteredChildren.length === 0
            ? node.children
            : filteredChildren,
      });
    }
  }
  return matched;
}

function collectBranchKeys(nodes: HierarchyNode[]): string[] {
  const keys: string[] = [];
  for (const n of nodes) {
    if (n.children.length > 0) {
      keys.push(n.treeKey);
      keys.push(...collectBranchKeys(n.children));
    }
  }
  return keys;
}

function findFirstLeaf(nodes: HierarchyNode[]): HierarchyNode | null {
  for (const n of nodes) {
    if (n.isLeaf) return n;
    const childLeaf = findFirstLeaf(n.children);
    if (childLeaf) return childLeaf;
  }
  return nodes[0] ?? null;
}

function findExactOrBestMatch(
  nodes: HierarchyNode[],
  query: string
): HierarchyNode | null {
  const q = query.trim().toLowerCase();
  if (!q) return null;
  for (const n of nodes) {
    if (n.title.toLowerCase() === q) return n;
    const hit = findExactOrBestMatch(n.children, query);
    if (hit) return hit;
  }
  return null;
}

function formatPageRange(page: number | null, endPage: number | null): string | null {
  if (page === null) return null;
  if (endPage !== null && endPage > page) {
    return `${page}–${endPage}`;
  }
  return `${page}`;
}

interface TreeNodeItemProps {
  node: HierarchyNode;
  depth: number;
  isSearching: boolean;
  expandedKeys: Set<string>;
  selectedKey: string | null;
  showAliases: boolean;
  onSelect: (node: HierarchyNode) => void;
  onToggleExpand: (treeKey: string) => void;
}

function TreeNodeItem({
  node,
  depth,
  isSearching,
  expandedKeys,
  selectedKey,
  showAliases,
  onSelect,
  onToggleExpand,
}: TreeNodeItemProps) {
  const hasChildren = node.children.length > 0;
  const isExpanded = isSearching || expandedKeys.has(node.treeKey);
  const isSelected = selectedKey === node.treeKey;
  const pageText = formatPageRange(node.page, node.endPage);

  return (
    <div>
      <div
        style={{ paddingLeft: `${depth * 18 + 10}px` }}
        onClick={() => {
          onSelect(node);
          if (hasChildren && !isSearching) {
            onToggleExpand(node.treeKey);
          }
        }}
        className={`group flex cursor-pointer items-center justify-between gap-2 rounded-xl py-2 pr-3 transition-colors duration-150 ${
          isSelected
            ? 'border border-[#8B5CF6]/45 bg-[#8B5CF6]/15 text-white'
            : 'border border-transparent text-[#CBD5E1] hover:bg-white/[0.04] hover:text-white'
        }`}
      >
        <div className="flex min-w-0 items-center gap-2">
          {hasChildren ? (
            <button
              type="button"
              onClick={(ev) => {
                ev.stopPropagation();
                onToggleExpand(node.treeKey);
              }}
              aria-label={isExpanded ? `Collapse ${node.title}` : `Expand ${node.title}`}
              className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-[#94A3B8] hover:bg-white/10 hover:text-white"
            >
              {isExpanded ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
            </button>
          ) : (
            <span className="flex h-5 w-5 shrink-0 items-center justify-center">
              <FileText className="h-3.5 w-3.5 text-[#3B82F6]" />
            </span>
          )}

          {hasChildren &&
            (isExpanded ? (
              <FolderOpen className="h-4 w-4 shrink-0 text-[#8B5CF6]" />
            ) : (
              <Folder className="h-4 w-4 shrink-0 text-[#94A3B8] group-hover:text-[#C4B5FD]" />
            ))}

          <span className="truncate text-xs font-medium sm:text-sm">{node.title}</span>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {showAliases && node.alias && (
            <span className="rounded-md border border-[#22D3EE]/35 bg-[#22D3EE]/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#67E8F9]">
              {node.alias}
            </span>
          )}
          {pageText && (
            <span className="font-mono text-[11px] text-[#94A3B8] tabular-nums">
              p.{pageText}
            </span>
          )}
        </div>
      </div>

      {hasChildren && isExpanded && (
        <div className="ml-4 mt-0.5 border-l border-white/[0.06]">
          {node.children.map((child) => (
            <TreeNodeItem
              key={child.treeKey}
              node={child}
              depth={depth + 1}
              isSearching={isSearching}
              expandedKeys={expandedKeys}
              selectedKey={selectedKey}
              showAliases={showAliases}
              onSelect={onSelect}
              onToggleExpand={onToggleExpand}
            />
          ))}
        </div>
      )}
    </div>
  );
}

export function ExplorerPage({ initialSearch = '', onNavigate }: ExplorerPageProps) {
  const { settings, updateSettings } = useSettings();
  const [dataset, setDataset] = useState<KnowledgeDataset | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [importMessage, setImportMessage] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [isCustomImport, setIsCustomImport] = useState(false);
  const [uploadingPdf, setUploadingPdf] = useState(false);
  const [dragActive, setDragActive] = useState(false);
  const [copiedCite, setCopiedCite] = useState(false);
  const [searchTerm, setSearchTerm] = useState(initialSearch);
  const [chapterFilter, setChapterFilter] = useState<string>('all');
  const [expandedKeys, setExpandedKeys] = useState<Set<string>>(new Set());
  const [selectedNode, setSelectedNode] = useState<HierarchyNode | null>(null);
  const [sectionContent, setSectionContent] = useState<SectionContentPayload | null>(null);
  const [contentLoading, setContentLoading] = useState(false);
  const [contentViewMode, setContentViewMode] = useState<'reconstructed' | 'original'>('reconstructed');
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pdfInputRef = useRef<HTMLInputElement>(null);

  const loadHierarchy = useCallback(async () => {
    setLoading(true);
    setError(null);
    setImportError(null);
    try {
      const payload = await stairApi.fetchSections(settings);
      setDataset(payload);
      setIsCustomImport(false);
      setExpandedKeys(new Set(payload.children.slice(0, 3).map((c) => c.treeKey)));
      const match = initialSearch ? findExactOrBestMatch(payload.children, initialSearch) : null;
      setSelectedNode(match ?? findFirstLeaf(payload.children));
    } catch (err) {
      // Fallback safely to complete local JSON or representative sample if backend fails
      if (settings.apiMode !== 'demo') {
        const { dataset: localDataset, fallbackReason } = await loadCompleteHierarchyDataset();
        setDataset(localDataset);
        setIsCustomImport(false);
        setExpandedKeys(new Set(localDataset.children.slice(0, 2).map((c) => c.treeKey)));
        setSelectedNode(findFirstLeaf(localDataset.children));
        setImportError(
          `Backend /api/sections failed (${
            err instanceof Error ? err.message : 'network error'
          }). Showing local dataset${fallbackReason ? `: ${fallbackReason}` : '.'}`
        );
      } else {
        setError(err instanceof Error ? err.message : 'Unable to load ToC hierarchy');
      }
    } finally {
      setLoading(false);
    }
  }, [settings, initialSearch]);

  useEffect(() => {
    void loadHierarchy();
  }, [loadHierarchy]);

  useEffect(() => {
    if (initialSearch) {
      setSearchTerm(initialSearch);
      setChapterFilter('all');
      if (dataset) {
        const hit = findExactOrBestMatch(dataset.children, initialSearch);
        if (hit) setSelectedNode(hit);
      }
    }
  }, [initialSearch, dataset]);

  useEffect(() => {
    let active = true;
    const secId = selectedNode?.sectionId;
    if (!secId) {
      setSectionContent(null);
      return;
    }
    setContentLoading(true);
    void stairApi
      .fetchSectionContent(secId, settings)
      .then((res) => {
        if (active) setSectionContent(res);
      })
      .catch(() => {
        if (active) setSectionContent(null);
      })
      .finally(() => {
        if (active) setContentLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedNode?.sectionId, settings]);

  const chapters = useMemo(() => {
    if (!dataset) return [];
    return dataset.children.map((ch) => ch.title);
  }, [dataset]);

  const filteredChildren = useMemo(() => {
    if (!dataset) return [];
    return filterTree(dataset.children, searchTerm, chapterFilter);
  }, [dataset, searchTerm, chapterFilter]);

  const visibleCounts = useMemo(() => countTreeNodes(filteredChildren), [filteredChildren]);
  const isFiltered = searchTerm.trim().length > 0 || chapterFilter !== 'all';

  const toggleExpand = useCallback((treeKey: string) => {
    setExpandedKeys((prev) => {
      const next = new Set(prev);
      if (next.has(treeKey)) next.delete(treeKey);
      else next.add(treeKey);
      return next;
    });
  }, []);

  const handleExpandAll = () => {
    if (!dataset) return;
    setExpandedKeys(new Set(collectBranchKeys(filteredChildren)));
  };

  const handleCollapseAll = () => {
    setExpandedKeys(new Set());
  };

  const handleImportJson = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setImportError(null);
    setImportMessage(null);
    try {
      const normalized = await importProjectJsonFiles(files);
      setDataset(normalized);
      setIsCustomImport(true);
      setChapterFilter('all');
      setSearchTerm('');
      setExpandedKeys(new Set(normalized.children.slice(0, 2).map((c) => c.treeKey)));
      setSelectedNode(findFirstLeaf(normalized.children));
      setImportMessage(
        `Validated ${normalized.totalNodes.toLocaleString()} ToC nodes and ${normalized.leafSections.toLocaleString()} leaf sections.`
      );
    } catch (err) {
      setImportError(
        err instanceof Error ? err.message : 'Failed to validate imported JSON file(s).'
      );
    } finally {
      e.target.value = '';
    }
  };

  const processPdfFile = async (file: File) => {
    setImportError(null);
    setImportMessage(null);
    setUploadingPdf(true);
    try {
      const res = await stairApi.uploadPdf(file, settings);
      setDataset(res.dataset);
      setIsCustomImport(true);
      setChapterFilter('all');
      setSearchTerm('');
      setExpandedKeys(new Set(res.dataset.children.slice(0, 3).map((c) => c.treeKey)));
      setSelectedNode(findFirstLeaf(res.dataset.children));
      setImportMessage(
        `${res.message} (${res.tocSource}). Switch to Retrieval Playground to query this PDF.`
      );
    } catch (err) {
      setImportError(
        err instanceof Error ? err.message : 'Failed to extract uploaded PDF corpus.'
      );
    } finally {
      setUploadingPdf(false);
    }
  };

  const handleUploadPdf = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    await processPdfFile(file);
    e.target.value = '';
  };

  const handleDropPdf = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file && (file.name.toLowerCase().endsWith('.pdf') || file.type === 'application/pdf')) {
      void processPdfFile(file);
    } else if (file) {
      setImportError('Drop a valid .pdf textbook or research paper file.');
    }
  };

  const handleResetDefault = async () => {
    setImportMessage(null);
    setImportError(null);
    setChapterFilter('all');
    setSearchTerm('');
    if (dataset?.sourceLabel?.startsWith('Uploaded PDF') && settings.apiMode !== 'demo') {
      try {
        await stairApi.resetCorpus(settings);
      } catch {
        // Fallback to reloading sections
      }
    }
    void loadHierarchy();
  };

  if (loading) {
    return <LoadingState message="Validating and loading Dive into Deep Learning hierarchy..." />;
  }

  if (error || !dataset) {
    return (
      <ErrorState
        title="Knowledge Explorer unavailable"
        message={error ?? 'No hierarchy payload available.'}
        onRetry={() => void loadHierarchy()}
        onFallbackToDemo={
          settings.apiMode !== 'demo'
            ? () => updateSettings({ apiMode: 'demo' })
            : undefined
        }
      />
    );
  }

  const selectedPageText = selectedNode
    ? formatPageRange(selectedNode.page, selectedNode.endPage)
    : null;

  return (
    <div
      className="space-y-6"
      onDragOver={(e) => {
        e.preventDefault();
        if (!dragActive) setDragActive(true);
      }}
      onDragLeave={() => setDragActive(false)}
      onDrop={handleDropPdf}
    >
      {dragActive && (
        <div className="rounded-2xl border-2 border-dashed border-[#22D3EE] bg-[#22D3EE]/10 px-6 py-4 text-center text-sm font-semibold text-[#67E8F9]">
          Drop a PDF textbook or paper here to extract its ToC &amp; section index automatically
        </div>
      )}
      {/* Header & JSON Importer */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-extrabold tracking-tight text-[#F8FAFC] sm:text-3xl">
              Knowledge Explorer
            </h1>
            {dataset.isSample ? (
              <DemoBadge
                label={`Sample Fallback (${dataset.totalNodes}/${1037} nodes)`}
                variant="demo"
              />
            ) : (
              <DemoBadge
                label={`Complete Hierarchy (${dataset.totalNodes.toLocaleString()} ToC nodes)`}
                variant="verified"
              />
            )}
          </div>
          <p className="mt-1.5 text-sm text-[#94A3B8]">
            Root: <span className="font-semibold text-[#F8FAFC]">{dataset.title}</span> ·{' '}
            {dataset.sourceLabel}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <input
            ref={pdfInputRef}
            type="file"
            accept=".pdf,application/pdf"
            onChange={(ev) => void handleUploadPdf(ev)}
            className="hidden"
          />
          <button
            type="button"
            disabled={uploadingPdf}
            onClick={() => pdfInputRef.current?.click()}
            className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[#22D3EE]/40 bg-[#22D3EE]/15 px-3.5 py-2 text-xs font-semibold text-[#A5F3FC] transition-colors hover:bg-[#22D3EE]/25 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <FileText className="h-3.5 w-3.5" />
            {uploadingPdf ? 'Extracting PDF...' : 'Upload PDF Textbook'}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".json,application/json"
            onChange={handleImportJson}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-[#8B5CF6]/40 bg-[#8B5CF6]/15 px-3.5 py-2 text-xs font-semibold text-[#DDD6FE] transition-colors hover:bg-[#8B5CF6]/25"
          >
            <Upload className="h-3.5 w-3.5" />
            Import Project JSON(s)
          </button>
          {(isCustomImport || Boolean(dataset.sourceLabel?.startsWith('Uploaded PDF'))) && (
            <button
              type="button"
              onClick={() => void handleResetDefault()}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.05] px-3.5 py-2 text-xs font-semibold text-[#F8FAFC] transition-colors hover:bg-white/[0.1]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Restore D2L Corpus
            </button>
          )}
        </div>
      </div>

      {/* Node Counters Strip */}
      <section aria-label="Hierarchy Node Counters" className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">Total ToC Nodes</p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#F8FAFC] tabular-nums">
              {dataset.totalNodes.toLocaleString()}
            </p>
          </div>
          <GitBranch className="h-5 w-5 text-[#8B5CF6]" />
        </GlassCard>

        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">Leaf Sections</p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#22D3EE] tabular-nums">
              {dataset.leafSections.toLocaleString()}
            </p>
          </div>
          <Layers className="h-5 w-5 text-[#22D3EE]" />
        </GlassCard>

        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">Chapters Loaded</p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#93C5FD] tabular-nums">
              {chapters.length}
            </p>
          </div>
          <BookOpen className="h-5 w-5 text-[#3B82F6]" />
        </GlassCard>

        <GlassCard className="flex items-center justify-between p-4">
          <div>
            <p className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
              {isFiltered ? 'Filtered View' : 'Book Pages'}
            </p>
            <p className="mt-1 font-mono text-xl font-bold text-emerald-300 tabular-nums sm:text-2xl">
              {isFiltered
                ? `${visibleCounts.total} (${visibleCounts.leaves} leaves)`
                : dataset.totalBookPages.toLocaleString()}
            </p>
          </div>
          <CheckCircle2 className="h-5 w-5 text-emerald-300" />
        </GlassCard>
      </section>

      {importMessage && (
        <div className="flex items-center gap-2.5 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-300" />
          <span>{importMessage}</span>
        </div>
      )}

      {importError && (
        <ErrorState
          title="Hierarchy JSON Notice"
          message={importError}
          onRetry={() => setImportError(null)}
        />
      )}

      {/* Search, Chapter Filter & Tree Controls */}
      <GlassCard className="p-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-1 flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-3.5 h-4 w-4 -translate-y-1/2 text-[#94A3B8]" />
              <input
                type="search"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Search section titles, section IDs, or aliases (e.g. Derivatives, Bi)..."
                aria-label="Search hierarchy section titles"
                className="w-full rounded-xl border border-white/[0.1] bg-[#0D1222]/90 py-2.5 pr-4 pl-10 text-sm text-[#F8FAFC] placeholder-[#64748B] focus:border-[#8B5CF6]/60 focus:outline-none"
              />
            </div>

            <div className="relative sm:w-64">
              <Filter className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#94A3B8]" />
              <select
                value={chapterFilter}
                onChange={(e) => {
                  const nextChapter = e.target.value;
                  setChapterFilter(nextChapter);
                  if (nextChapter !== 'all' && dataset) {
                    const chNode = dataset.children.find((c) => c.title === nextChapter);
                    if (chNode) {
                      setExpandedKeys((prev) => new Set([...prev, chNode.treeKey]));
                      setSelectedNode(chNode);
                    }
                  }
                }}
                aria-label="Filter by chapter"
                className="w-full cursor-pointer rounded-xl border border-white/[0.1] bg-[#0D1222]/90 py-2.5 pr-3 pl-9 text-sm text-[#F8FAFC] focus:border-[#8B5CF6]/60 focus:outline-none"
              >
                <option value="all">All Chapters ({chapters.length})</option>
                {chapters.map((ch) => (
                  <option key={ch} value={ch}>
                    {ch}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleExpandAll}
              className="cursor-pointer rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2 text-xs font-semibold text-[#CBD5E1] transition-colors hover:bg-white/[0.08] hover:text-white"
            >
              Expand All
            </button>
            <button
              type="button"
              onClick={handleCollapseAll}
              className="cursor-pointer rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2 text-xs font-semibold text-[#CBD5E1] transition-colors hover:bg-white/[0.08] hover:text-white"
            >
              Collapse All
            </button>
          </div>
        </div>
      </GlassCard>

      {/* Main Split View: Recursive Tree + Section Details Panel */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Recursive Tree */}
        <GlassCard className="p-4 lg:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-3">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-[#22D3EE]" />
              <span className="text-sm font-bold text-[#F8FAFC]">{dataset.title}</span>
            </div>
            <span className="font-mono text-xs text-[#94A3B8]">
              {visibleCounts.total.toLocaleString()} nodes · {visibleCounts.leaves.toLocaleString()} leaves shown
            </span>
          </div>

          {filteredChildren.length === 0 ? (
            <EmptyState
              title="No sections match your filter"
              description={`No chapters, sections, or aliases matched your current search or chapter filter.`}
              actionLabel="Reset Filters"
              onAction={() => {
                setSearchTerm('');
                setChapterFilter('all');
              }}
            />
          ) : (
            <div className="max-h-[600px] space-y-1 overflow-y-auto pr-1">
              {filteredChildren.map((node) => (
                <TreeNodeItem
                  key={node.treeKey}
                  node={node}
                  depth={0}
                  isSearching={searchTerm.trim().length > 0}
                  expandedKeys={expandedKeys}
                  selectedKey={selectedNode?.treeKey ?? null}
                  showAliases={settings.showAliases}
                  onSelect={setSelectedNode}
                  onToggleExpand={toggleExpand}
                />
              ))}
            </div>
          )}
        </GlassCard>

        {/* Section Details Panel */}
        <GlassCard className="p-6 lg:col-span-5">
          {selectedNode ? (
            <div className="space-y-5">
              <div className="border-b border-white/[0.07] pb-4">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                      selectedNode.isLeaf
                        ? 'border-[#22D3EE]/35 bg-[#22D3EE]/10 text-[#67E8F9]'
                        : 'border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-[#C4B5FD]'
                    }`}
                  >
                    {selectedNode.isLeaf
                      ? 'Leaf Target Section'
                      : `Level ${selectedNode.level} Container`}
                  </span>
                  {selectedNode.alias && (
                    <span className="rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-300">
                      Alias: {selectedNode.alias}
                    </span>
                  )}
                </div>

                <h2 className="mt-3 text-xl font-bold text-[#F8FAFC]">{selectedNode.title}</h2>
                {selectedNode.sectionId ? (
                  <p className="mt-1 font-mono text-xs text-[#94A3B8]">{selectedNode.sectionId}</p>
                ) : (
                  <p className="mt-1 text-xs text-[#64748B]">
                    Non-leaf hierarchy node (no leaf section_id assigned in registry)
                  </p>
                )}

                <div className="mt-3 flex flex-wrap items-center gap-2">
                  {onNavigate && (
                    <button
                      type="button"
                      onClick={() => onNavigate('playground', `Explain ${selectedNode.title}`)}
                      className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-gradient-to-r from-[#8B5CF6] to-[#3B82F6] px-3 py-1.5 text-xs font-semibold text-white transition-opacity hover:opacity-95"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      Ask in Playground
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      const cite = `${dataset.title} › ${selectedNode.hierarchyPath.join(' › ')} (${selectedPageText ?? 'n.p.'})${selectedNode.alias ? ` [${selectedNode.alias}]` : ''}`;
                      void navigator.clipboard.writeText(cite).then(() => {
                        setCopiedCite(true);
                        setTimeout(() => setCopiedCite(false), 1800);
                      });
                    }}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.05] px-3 py-1.5 text-xs font-semibold text-[#CBD5E1] hover:bg-white/[0.1] hover:text-white"
                  >
                    {copiedCite ? (
                      <>
                        <Check className="h-3.5 w-3.5 text-emerald-300" />
                        Copied Citation
                      </>
                    ) : (
                      <>
                        <Copy className="h-3.5 w-3.5 text-[#22D3EE]" />
                        Copy Citation
                      </>
                    )}
                  </button>
                </div>
              </div>

              {/* Breadcrumb Path */}
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[#94A3B8]">
                  Hierarchy Path
                </p>
                <div className="mt-2 flex flex-wrap items-center gap-1.5">
                  <span className="rounded-lg bg-white/[0.05] px-2 py-1 text-xs text-[#94A3B8]">
                    {dataset.title}
                  </span>
                  {selectedNode.hierarchyPath.map((segment, idx) => (
                    <React.Fragment key={`${segment}-${idx}`}>
                      <ChevronRight className="h-3.5 w-3.5 text-[#64748B]" />
                      <span className="rounded-lg border border-white/[0.08] bg-[#0D1222] px-2.5 py-1 text-xs font-medium text-[#F8FAFC]">
                        {segment}
                      </span>
                    </React.Fragment>
                  ))}
                </div>
              </div>

              {/* Metadata Grid — strictly displaying only available fields */}
              <dl className="grid grid-cols-2 gap-3">
                <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
                  <dt className="text-[11px] uppercase tracking-wider text-[#94A3B8]">PDF Pages</dt>
                  <dd className="mt-1 font-mono text-lg font-bold text-[#F8FAFC] tabular-nums">
                    {selectedPageText ?? 'Not available'}
                  </dd>
                </div>

                <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
                  <dt className="text-[11px] uppercase tracking-wider text-[#94A3B8]">Section Alias</dt>
                  <dd className="mt-1 font-mono text-lg font-bold text-[#22D3EE]">
                    {selectedNode.alias ?? '—'}
                  </dd>
                </div>

                <div className="col-span-2 rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
                  <dt className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                    Section ID
                  </dt>
                  <dd className="mt-1 break-all font-mono text-xs font-semibold text-[#F8FAFC]">
                    {selectedNode.sectionId ?? 'Not assigned (non-leaf node)'}
                  </dd>
                </div>

                <div className="col-span-2 rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
                  <dt className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                    Parent Title &amp; Chapter
                  </dt>
                  <dd className="mt-1 text-sm font-semibold text-[#F8FAFC]">
                    {selectedNode.parentTitle ?? 'Top-Level Chapter (No Parent)'}
                  </dd>
                  <p className="mt-0.5 text-xs text-[#94A3B8]">
                    Chapter: {selectedNode.chapterTitle}
                  </p>
                </div>

                <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
                  <dt className="text-[11px] uppercase tracking-wider text-[#94A3B8]">Tree Level</dt>
                  <dd className="mt-1 font-mono text-base font-semibold text-[#C4B5FD]">
                    Level {selectedNode.level}
                  </dd>
                </div>

                <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
                  <dt className="text-[11px] uppercase tracking-wider text-[#94A3B8]">
                    {selectedNode.charCount !== null ? 'Extracted Chars' : 'Child Nodes'}
                  </dt>
                  <dd className="mt-1 font-mono text-base font-semibold text-[#F8FAFC] tabular-nums">
                    {selectedNode.charCount !== null
                      ? selectedNode.charCount.toLocaleString()
                      : selectedNode.children.length}
                  </dd>
                </div>
              </dl>

              {/* Section Text Preview */}
              {selectedNode.sectionId && (
                <div className="rounded-xl border border-white/[0.08] bg-[#0D1222]/90 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-2.5">
                    <span className="text-xs font-bold uppercase tracking-wider text-[#94A3B8]">
                      Section Text Preview
                    </span>
                    {sectionContent?.reconstructedText && (
                      <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] p-0.5">
                        <button
                          type="button"
                          onClick={() => setContentViewMode('reconstructed')}
                          className={`cursor-pointer rounded-md px-2 py-0.5 text-[10px] font-semibold ${
                            contentViewMode === 'reconstructed'
                              ? 'bg-[#22D3EE]/20 text-[#67E8F9]'
                              : 'text-[#94A3B8] hover:text-white'
                          }`}
                        >
                          V4 Clean
                        </button>
                        <button
                          type="button"
                          onClick={() => setContentViewMode('original')}
                          className={`cursor-pointer rounded-md px-2 py-0.5 text-[10px] font-semibold ${
                            contentViewMode === 'original'
                              ? 'bg-[#8B5CF6]/25 text-[#DDD6FE]'
                              : 'text-[#94A3B8] hover:text-white'
                          }`}
                        >
                          Original
                        </button>
                      </div>
                    )}
                  </div>

                  {contentLoading ? (
                    <p className="mt-3 text-xs text-[#94A3B8]">Loading section text...</p>
                  ) : sectionContent ? (
                    <div className="mt-3 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#94A3B8]">
                        <span>{sectionContent.reconstructionStatus}</span>
                        <span className="font-mono">
                          {contentViewMode === 'reconstructed' && sectionContent.reconstructedCharCount
                            ? `${sectionContent.reconstructedCharCount.toLocaleString()} chars`
                            : `${sectionContent.originalCharCount.toLocaleString()} chars`}
                        </span>
                      </div>
                      <pre className="max-h-56 overflow-y-auto whitespace-pre-wrap rounded-lg bg-black/25 p-3 font-mono text-[11px] leading-relaxed text-[#CBD5E1]">
                        {contentViewMode === 'reconstructed' && sectionContent.reconstructedText
                          ? sectionContent.reconstructedText
                          : sectionContent.originalText}
                      </pre>
                    </div>
                  ) : (
                    <p className="mt-2.5 text-xs leading-relaxed text-[#94A3B8]">
                      {settings.apiMode === 'demo'
                        ? 'Full 777-section text preview is served via FastAPI (/api/sections/{section_id}). Switch to MOCK BACKEND or LIVE COLAB mode in Settings to stream full raw & V4 text.'
                        : 'Section text preview unavailable for this entry.'}
                    </p>
                  )}
                </div>
              )}

              <div className="rounded-xl border border-[#3B82F6]/25 bg-[#3B82F6]/[0.07] p-3.5 text-xs text-[#CBD5E1]">
                <div className="flex items-center gap-2 font-semibold text-[#93C5FD]">
                  <FileCode2 className="h-4 w-4" />
                  Multi-File Project Import Ready
                </div>
                <p className="mt-1 leading-relaxed text-[#94A3B8]">
                  Select <code className="font-mono text-[#F8FAFC]">toc.json</code>,{' '}
                  <code className="font-mono text-[#F8FAFC]">section_registry.json</code>, and{' '}
                  <code className="font-mono text-[#F8FAFC]">section_alias_map.json</code> together
                  via &ldquo;Import Project JSON(s)&rdquo; to re-validate custom exports.
                </p>
              </div>
            </div>
          ) : (
            <EmptyState
              title="Select a section node"
              description="Click any chapter or leaf section in the tree to view its page range, parent title, section ID, and STAIR alias."
            />
          )}
        </GlassCard>
      </div>
    </div>
  );
}
