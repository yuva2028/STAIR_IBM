"""
Dynamic PDF corpus management and shared V5 hybrid / flat-RAG helpers for STAIR.

Uploaded PDFs are extracted into ``data/uploads/active_corpus.json`` without
touching or overwriting the canonical *Dive into Deep Learning* files under
``data/processed/``, ``data/datasets/``, or ``data/structures/``.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
ACTIVE_CORPUS_PATH = UPLOADS_DIR / "active_corpus.json"

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB guard

_CACHE_LOCK = threading.Lock()
_CACHED_CORPUS_KEY: str | None = None
_CACHED_HYBRID_RETRIEVER: Any = None
_CACHED_FLAT_INDEX: Any = None


def _invalidate_caches() -> None:
    global _CACHED_CORPUS_KEY, _CACHED_HYBRID_RETRIEVER, _CACHED_FLAT_INDEX
    with _CACHE_LOCK:
        _CACHED_CORPUS_KEY = None
        _CACHED_HYBRID_RETRIEVER = None
        _CACHED_FLAT_INDEX = None


def _safe_filename(filename: str) -> str:
    base = Path(filename or "uploaded_textbook.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not cleaned:
        cleaned = "uploaded_textbook"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "section").lower()).strip("_")
    return slug[:40] or "section"


def _index_to_alias(idx: int) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    first = alphabet[(idx // len(alphabet)) % len(alphabet)]
    second = alphabet[idx % len(alphabet)]
    return f"{first}{second}"


def get_active_corpus() -> dict[str, Any] | None:
    """Return parsed ``data/uploads/active_corpus.json`` if an uploaded corpus is active."""
    if not ACTIVE_CORPUS_PATH.exists():
        return None
    try:
        data = json.loads(ACTIVE_CORPUS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("tocTree"), dict) and isinstance(data.get("sections"), list):
            return data
    except Exception:
        return None
    return None


def _build_page_fallback_toc(pages: list[Any], doc_title: str) -> list[Any]:
    """Build lightweight ToC entries when a PDF has neither bookmarks nor numbered headings."""
    from stair.pdf.extractor import ToCEntry

    if not pages:
        return [ToCEntry(level=1, title=doc_title or "Document", page_number=1)]

    entries: list[ToCEntry] = []
    step = 2 if len(pages) > 6 else 1
    for idx in range(0, len(pages), step):
        start_pg = pages[idx].page_number
        end_pg = pages[min(idx + step - 1, len(pages) - 1)].page_number
        first_line = ""
        for ln in pages[idx].text.splitlines():
            cand = ln.strip()
            if len(cand) >= 4 and not cand.isdigit():
                first_line = cand[:60]
                break
        label = first_line or (
            f"Pages {start_pg}–{end_pg}" if end_pg > start_pg else f"Page {start_pg}"
        )
        entries.append(ToCEntry(level=1, title=label, page_number=start_pg))
    return entries


def ingest_uploaded_pdf(pdf_bytes: bytes, filename: str) -> dict[str, Any]:
    """
    Validate, extract, structure, and activate an uploaded PDF corpus.

    Leaves all canonical D2L artifacts in ``data/processed/`` and
    ``data/datasets/`` untouched.
    """
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded PDF exceeds the 50 MB size limit.")
    if b"%PDF" not in pdf_bytes[:1024]:
        raise ValueError("Uploaded file does not appear to be a valid PDF document.")

    from src.stair.text_normalizer import TextNormalizer
    from stair.pdf.extractor import PDFExtractor
    from stair.structure.builder import HierarchyBuilder, SectionMapper

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = _safe_filename(filename)
    pdf_path = UPLOADS_DIR / safe_name
    pdf_path.write_bytes(pdf_bytes)

    with PDFExtractor(pdf_path) as ex:
        pages = ex.extract_pages()
        toc_entries = ex.extract_toc()
        raw_meta = ex.metadata

    total_pages = len(pages)
    toc_source = "Native PDF Bookmarks / Heuristic Headings"
    if not toc_entries:
        toc_entries = _build_page_fallback_toc(pages, pdf_path.stem.replace("_", " ").title())
        toc_source = "Page-Span Fallback Sections (PDF had no outline bookmarks)"

    doc_title = (raw_meta.get("title") or "").strip() or pdf_path.stem.replace("_", " ").title()
    builder = HierarchyBuilder(
        toc_entries=toc_entries,
        total_pages=total_pages,
        doc_title=doc_title,
        metadata={"source_file": safe_name, "total_pages": total_pages},
    )
    tree = builder.build()
    mapper = SectionMapper(tree, pages)
    mapper.map_sections()

    leaves = tree.leaf_sections()
    normalizer = TextNormalizer([{"text": leaf.text or ""} for leaf in leaves])
    sections_list: list[dict[str, Any]] = []
    leaf_lookup: dict[tuple[str, int, int, str | None], dict[str, Any]] = {}

    for idx, leaf in enumerate(leaves):
        sec_id = f"sec_{idx:04d}_{_slugify(leaf.title)}"
        alias = _index_to_alias(idx)
        norm_text = normalizer.normalize_text(leaf.text or "")
        entry = {
            "section_id": sec_id,
            "alias": alias,
            "title": leaf.title,
            "level": leaf.level,
            "page": int(leaf.page),
            "end_page": int(leaf.end_page),
            "parent_title": leaf.parent_title,
            "chapter_title": leaf.parent_title or leaf.title,
            "hierarchy_path": [p for p in [leaf.parent_title, leaf.title] if p] or [leaf.title],
            "text": leaf.text or "",
            "reconstructed_text": leaf.text or "",
            "normalized_text": norm_text,
            "char_count": len(leaf.text or ""),
            "source": leaf.source,
        }
        sections_list.append(entry)
        leaf_lookup[(leaf.title, int(leaf.page), int(leaf.end_page), leaf.parent_title)] = entry

    counter = [0]

    def convert(node: Any, chapter_title: str | None = None, path_prefix: list[str] | None = None) -> dict[str, Any]:
        counter[0] += 1
        lvl = int(node.level)
        if lvl == 1 or chapter_title is None:
            chapter_title = node.title
        cur_path = [*(path_prefix or []), node.title]
        children = [convert(ch, chapter_title, cur_path) for ch in node.children]
        is_leaf = len(children) == 0
        leaf_info = (
            leaf_lookup.get((node.title, int(node.page), int(node.end_page), node.parent_title))
            if is_leaf
            else None
        )
        if leaf_info is not None:
            leaf_info["chapter_title"] = chapter_title or node.title
            leaf_info["hierarchy_path"] = cur_path

        return {
            "treeKey": f"up_node_{counter[0]:04d}",
            "sectionId": leaf_info["section_id"] if leaf_info else None,
            "title": node.title,
            "level": lvl,
            "page": int(node.page),
            "endPage": int(node.end_page),
            "parentTitle": node.parent_title,
            "chapterTitle": chapter_title or node.title,
            "isLeaf": is_leaf,
            "alias": leaf_info["alias"] if leaf_info else None,
            "charCount": leaf_info["char_count"] if leaf_info else None,
            "hierarchyPath": cur_path,
            "children": children,
        }

    tree_children = [convert(ch) for ch in tree.children]

    def count_nodes(nodes: list[dict[str, Any]]) -> tuple[int, int]:
        tot = 0
        lvs = 0
        for n in nodes:
            tot += 1
            if n["isLeaf"]:
                lvs += 1
            ct, cl = count_nodes(n["children"])
            tot += ct
            lvs += cl
        return tot, lvs

    total_nodes, leaf_sections = count_nodes(tree_children)
    toc_tree = {
        "title": doc_title,
        "totalBookPages": total_pages,
        "totalNodes": total_nodes,
        "leafSections": leaf_sections,
        "isSample": False,
        "isDemo": False,
        "validationStatus": "Validated",
        "sourceLabel": f"Uploaded PDF Corpus ({safe_name} · {toc_source})",
        "children": tree_children,
    }

    corpus_payload = {
        "filename": safe_name,
        "title": doc_title,
        "totalPages": total_pages,
        "totalNodes": total_nodes,
        "leafSections": leaf_sections,
        "tocSource": toc_source,
        "uploadedAt": datetime.now(timezone.utc).isoformat(),
        "tocTree": toc_tree,
        "sections": sections_list,
    }
    ACTIVE_CORPUS_PATH.write_text(json.dumps(corpus_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _invalidate_caches()
    return corpus_payload


def reset_active_corpus() -> None:
    """Deactivate any uploaded PDF corpus and restore the canonical D2L corpus."""
    if ACTIVE_CORPUS_PATH.exists():
        ACTIVE_CORPUS_PATH.unlink()
    _invalidate_caches()


def _load_active_section_dicts() -> tuple[str, list[dict[str, Any]], dict[str, str]]:
    """Return `(cache_key, sections_list, alias_to_id)` for active uploaded or default D2L corpus."""
    active = get_active_corpus()
    if active is not None:
        alias_to_id = {
            s["alias"]: s["section_id"]
            for s in active["sections"]
            if s.get("alias") and s.get("section_id")
        }
        return f"upload:{active.get('uploadedAt', active.get('filename'))}", active["sections"], alias_to_id

    recon_p = DATA_DIR / "processed" / "sections_reconstructed_v4.json"
    raw_p = DATA_DIR / "processed" / "sections.json"
    reg_p = DATA_DIR / "datasets" / "section_registry.json"
    amap_p = DATA_DIR / "datasets" / "section_alias_map.json"

    sections_path = recon_p if recon_p.exists() else raw_p
    sections = json.loads(sections_path.read_text(encoding="utf-8"))
    reg = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else []
    amap = json.loads(amap_p.read_text(encoding="utf-8")) if amap_p.exists() else {}
    alias_to_id = amap.get("alias_to_id", {})
    id_to_alias = {v: k for k, v in alias_to_id.items()}

    reg_by_idx = {r.get("index", i): r for i, r in enumerate(reg)}
    enriched: list[dict[str, Any]] = []
    for idx, s in enumerate(sections):
        reg_hit = reg_by_idx.get(idx, {})
        sid = s.get("section_id") or reg_hit.get("section_id") or f"sec_{idx:04d}"
        enriched.append(
            {
                "section_id": sid,
                "alias": s.get("alias") or id_to_alias.get(sid, ""),
                "title": s.get("title", ""),
                "page": int(s.get("page", 1)),
                "end_page": int(s.get("end_page", s.get("page", 1))),
                "parent_title": s.get("parent_title"),
                "chapter_title": s.get("chapter_title") or reg_hit.get("chapter_title") or s.get("parent_title") or s.get("title", ""),
                "hierarchy_path": s.get("hierarchy_path") or reg_hit.get("hierarchy_path") or [s.get("title", "")],
                "reconstructed_text": s.get("reconstructed_text") or s.get("text", ""),
                "normalized_text": s.get("normalized_text") or s.get("reconstructed_text") or s.get("text", ""),
            }
        )
    return "d2l_v5", enriched, alias_to_id


def get_active_hybrid_and_flat_indices() -> tuple[Any, Any]:
    """Lazily build/cache `(HybridSectionRetriever, FAISSChunkIndex)` for the active corpus."""
    global _CACHED_CORPUS_KEY, _CACHED_HYBRID_RETRIEVER, _CACHED_FLAT_INDEX
    from rag.chunking import TextChunker
    from rag.indexing import FAISSChunkIndex
    from stair.retrieval.hybrid import HybridSectionRetriever

    key, sections, _alias_to_id = _load_active_section_dicts()
    with _CACHE_LOCK:
        if _CACHED_CORPUS_KEY == key and _CACHED_HYBRID_RETRIEVER is not None and _CACHED_FLAT_INDEX is not None:
            return _CACHED_HYBRID_RETRIEVER, _CACHED_FLAT_INDEX

        retriever = HybridSectionRetriever(sections=sections)
        chunker = TextChunker(chunk_size=512, chunk_overlap=64, min_chunk_words=20)
        chunk_dicts: list[dict[str, Any]] = []
        for s_idx, sec in enumerate(sections):
            txt = sec.get("normalized_text") or sec.get("reconstructed_text") or sec.get("text") or ""
            pg = int(sec.get("page", 1))
            end_pg = int(sec.get("end_page", pg))
            pieces = chunker.chunk_text(txt, page_number=pg)
            if not pieces and txt.strip():
                short_chunker = TextChunker(chunk_size=512, chunk_overlap=64, min_chunk_words=1)
                pieces = short_chunker.chunk_text(txt, page_number=pg)
            for c_idx, ch in enumerate(pieces):
                chunk_dicts.append(
                    {
                        "chunk_id": f"{sec['section_id']}::c{s_idx}_{c_idx}",
                        "text": ch.text,
                        "start_page": pg,
                        "end_page": end_pg,
                        "section_id": sec["section_id"],
                        "title": sec.get("title", ""),
                        "chapter_title": sec.get("chapter_title") or sec.get("parent_title") or "",
                    }
                )

        flat_index = FAISSChunkIndex(embedder=retriever.embedder)
        if chunk_dicts:
            flat_index.build(chunk_dicts)

        _CACHED_CORPUS_KEY = key
        _CACHED_HYBRID_RETRIEVER = retriever
        _CACHED_FLAT_INDEX = flat_index
        return retriever, flat_index
