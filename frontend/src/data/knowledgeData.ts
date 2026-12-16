import rawSampleHierarchy from './knowledgeHierarchySample.json';
import type { HierarchyNode, KnowledgeDataset } from '../types/stair';

export const SAMPLE_KNOWLEDGE_DATA: KnowledgeDataset = {
  ...(rawSampleHierarchy as KnowledgeDataset),
  isSample: true,
  isDemo: true,
  validationStatus: 'Fallback Sample',
  sourceLabel: 'Representative Sample Fallback (7 Chapters · 304 / 1,037 ToC Nodes)',
};

interface RawTocNode {
  treeKey?: string;
  title?: unknown;
  level?: unknown;
  page?: unknown;
  end_page?: unknown;
  endPage?: unknown;
  parent_title?: unknown;
  parentTitle?: unknown;
  chapter_title?: unknown;
  chapterTitle?: unknown;
  section_id?: unknown;
  sectionId?: unknown;
  alias?: unknown;
  char_count?: unknown;
  charCount?: unknown;
  hierarchy_path?: unknown;
  hierarchyPath?: unknown;
  children?: unknown;
}

interface RawRegistryEntry {
  section_id?: string;
  title?: string;
  page?: number;
  end_page?: number;
  parent_title?: string | null;
  chapter_title?: string;
  char_count?: number;
  hierarchy_path?: string[];
}

interface RawAliasMap {
  alias_to_id?: Record<string, string>;
}

export interface ImportSupplementalContext {
  registry?: RawRegistryEntry[];
  idToAlias?: Record<string, string>;
}

function asOptionalString(v: unknown): string | null {
  return typeof v === 'string' && v.trim().length > 0 ? v : null;
}

function asOptionalNumber(v: unknown): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function validateAndNormalizeNode(
  raw: unknown,
  chapterTitle: string | null,
  counter: { count: number },
  ctx?: ImportSupplementalContext
): HierarchyNode {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Invalid ToC node: expected JSON object.');
  }

  const obj = raw as RawTocNode;
  if (typeof obj.title !== 'string' || obj.title.trim().length === 0) {
    throw new Error(`Invalid ToC node at index ${counter.count + 1}: missing string "title".`);
  }

  counter.count += 1;
  const title = obj.title;
  const level = asOptionalNumber(obj.level) ?? 1;
  const effectiveChapter =
    level === 1
      ? title
      : asOptionalString(obj.chapterTitle) ??
        asOptionalString(obj.chapter_title) ??
        chapterTitle ??
        title;

  if (obj.children !== undefined && !Array.isArray(obj.children)) {
    throw new Error(`Invalid "children" field on node "${title}": expected array.`);
  }

  const rawChildren = Array.isArray(obj.children) ? obj.children : [];
  const children = rawChildren.map((ch) =>
    validateAndNormalizeNode(ch, effectiveChapter, counter, ctx)
  );
  const isLeaf = children.length === 0;

  const page = asOptionalNumber(obj.page);
  const endPage = asOptionalNumber(obj.endPage) ?? asOptionalNumber(obj.end_page);
  const parentTitle =
    asOptionalString(obj.parentTitle) ?? asOptionalString(obj.parent_title);

  // Lookup real registry metadata if supplemental section_registry.json was imported
  let regHit: RawRegistryEntry | undefined;
  if (isLeaf && ctx?.registry) {
    regHit =
      ctx.registry.find(
        (r) =>
          r.title === title &&
          r.page === page &&
          r.end_page === endPage &&
          (r.parent_title ?? null) === parentTitle
      ) ??
      ctx.registry.find(
        (r) => r.title === title && r.page === page && r.end_page === endPage
      );
  }

  const sectionId =
    asOptionalString(obj.sectionId) ??
    asOptionalString(obj.section_id) ??
    (regHit?.section_id ?? null);

  const alias =
    asOptionalString(obj.alias) ??
    (sectionId && ctx?.idToAlias ? ctx.idToAlias[sectionId] ?? null : null);

  const charCount =
    asOptionalNumber(obj.charCount) ??
    asOptionalNumber(obj.char_count) ??
    (typeof regHit?.char_count === 'number' ? regHit.char_count : null);

  const rawPath = Array.isArray(obj.hierarchyPath)
    ? obj.hierarchyPath.filter((p): p is string => typeof p === 'string')
    : Array.isArray(obj.hierarchy_path)
    ? obj.hierarchy_path.filter((p): p is string => typeof p === 'string')
    : regHit?.hierarchy_path ??
      (effectiveChapter !== title ? [effectiveChapter, title] : [title]);

  return {
    treeKey: asOptionalString(obj.treeKey) ?? `node_${String(counter.count).padStart(4, '0')}`,
    sectionId,
    title,
    level,
    page,
    endPage,
    parentTitle,
    chapterTitle: effectiveChapter,
    isLeaf,
    alias,
    charCount,
    hierarchyPath: rawPath,
    children,
  };
}

export function countTreeNodes(nodes: HierarchyNode[]): { total: number; leaves: number } {
  let total = 0;
  let leaves = 0;
  for (const node of nodes) {
    total += 1;
    if (node.isLeaf) leaves += 1;
    const sub = countTreeNodes(node.children);
    total += sub.total;
    leaves += sub.leaves;
  }
  return { total, leaves };
}

/**
 * Validates and parses STAIR hierarchy payloads (`toc.json`, pre-merged `knowledgeHierarchyFull.json`,
 * or flat `section_registry.json`), optionally enriching leaf nodes from `section_registry.json`
 * and `section_alias_map.json` without fabricating missing metadata.
 */
export function parseAndValidateHierarchyJson(
  payload: unknown,
  ctx?: ImportSupplementalContext,
  customLabel?: string
): KnowledgeDataset {
  const counter = { count: 0 };

  if (Array.isArray(payload)) {
    if (payload.length === 0) {
      throw new Error('Imported JSON array is empty.');
    }
    const nodes = payload.map((item) => validateAndNormalizeNode(item, null, counter, ctx));
    const counts = countTreeNodes(nodes);
    return {
      title: 'Dive into Deep Learning',
      totalBookPages: 1017,
      totalNodes: counts.total,
      leafSections: counts.leaves,
      isSample: false,
      isDemo: false,
      validationStatus: 'Validated',
      sourceLabel: customLabel ?? `Validated Flat Registry (${counts.total} sections)`,
      children: nodes,
    };
  }

  if (payload && typeof payload === 'object' && 'children' in payload) {
    const obj = payload as {
      title?: unknown;
      total_pages?: unknown;
      totalBookPages?: unknown;
      children?: unknown;
      sourceLabel?: unknown;
    };

    if (!Array.isArray(obj.children) || obj.children.length === 0) {
      throw new Error('Invalid ToC JSON: "children" must be a non-empty array of chapters.');
    }

    const nodes = obj.children.map((item) =>
      validateAndNormalizeNode(item, null, counter, ctx)
    );
    const counts = countTreeNodes(nodes);

    return {
      title: asOptionalString(obj.title) ?? 'Dive into Deep Learning',
      totalBookPages:
        asOptionalNumber(obj.totalBookPages) ?? asOptionalNumber(obj.total_pages) ?? 1017,
      totalNodes: counts.total,
      leafSections: counts.leaves,
      isSample: false,
      isDemo: false,
      validationStatus: 'Validated',
      sourceLabel:
        customLabel ??
        asOptionalString(obj.sourceLabel) ??
        `Validated Complete Hierarchy (${counts.total.toLocaleString()} ToC nodes · ${counts.leaves.toLocaleString()} leaves)`,
      children: nodes,
    };
  }

  throw new Error(
    'Unsupported JSON structure. Expected STAIR toc.json (object with "children") or section_registry.json (array).'
  );
}

/**
 * Multi-file importer helper: accepts 1–3 JSON files (toc.json, section_registry.json, section_alias_map.json).
 */
export async function importProjectJsonFiles(files: FileList | File[]): Promise<KnowledgeDataset> {
  const fileArray = Array.from(files);
  let tocPayload: unknown = null;
  let registryPayload: RawRegistryEntry[] | undefined;
  let idToAlias: Record<string, string> | undefined;
  let fallbackArrayPayload: unknown = null;

  for (const file of fileArray) {
    const text = await file.text();
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      throw new Error(`File "${file.name}" is not valid JSON.`);
    }

    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      if ('alias_to_id' in parsed) {
        const aliasMap = (parsed as RawAliasMap).alias_to_id ?? {};
        idToAlias = {};
        for (const [alias, secId] of Object.entries(aliasMap)) {
          idToAlias[secId] = alias;
        }
        continue;
      }
      if ('children' in parsed) {
        tocPayload = parsed;
        continue;
      }
    }

    if (Array.isArray(parsed)) {
      const first = parsed[0] as RawRegistryEntry | undefined;
      if (first && typeof first === 'object' && 'section_id' in first) {
        registryPayload = parsed as RawRegistryEntry[];
        fallbackArrayPayload = parsed;
        continue;
      }
      fallbackArrayPayload = parsed;
    }
  }

  if (tocPayload) {
    const sources = ['toc.json'];
    if (registryPayload) sources.push('section_registry.json');
    if (idToAlias) sources.push('section_alias_map.json');
    return parseAndValidateHierarchyJson(
      tocPayload,
      { registry: registryPayload, idToAlias },
      `Imported & Validated (${sources.join(' + ')})`
    );
  }

  if (fallbackArrayPayload) {
    return parseAndValidateHierarchyJson(
      fallbackArrayPayload,
      { registry: registryPayload, idToAlias },
      'Imported & Validated (section_registry.json)'
    );
  }

  throw new Error(
    'No valid STAIR toc.json or section_registry.json found in the selected file(s).'
  );
}

/**
 * Loads and validates the complete 1,037-node textbook hierarchy packaged from project JSON files.
 * Falls back cleanly to the 304-node representative sample if unavailable or invalid.
 */
export async function loadCompleteHierarchyDataset(): Promise<{
  dataset: KnowledgeDataset;
  fallbackReason?: string;
}> {
  try {
    const mod = await import('./knowledgeHierarchyFull.json');
    const validated = parseAndValidateHierarchyJson(mod.default);
    return { dataset: validated };
  } catch (err) {
    return {
      dataset: SAMPLE_KNOWLEDGE_DATA,
      fallbackReason:
        err instanceof Error
          ? err.message
          : 'Complete textbook JSON unavailable; displaying representative sample.',
    };
  }
}
