"""
stair/structure/builder.py
──────────────────────────
Milestone 2 — Hierarchical Document Tree Builder + Section Mapper.

Responsibilities
────────────────
1. Convert a flat list of ToCEntry objects into a nested DocumentTree.
2. For every leaf section: resolve start/end pages and extract text.
3. Serialise the full hierarchy to JSON (document.json, toc.json, sections.json).

Usage
─────
    from stair.pdf.extractor import PDFExtractor
    from stair.structure.builder import HierarchyBuilder, SectionMapper

    with PDFExtractor("book.pdf") as ex:
        pages = ex.extract_pages()
        toc   = ex.extract_toc()

    builder = HierarchyBuilder(toc, total_pages=len(pages))
    tree    = builder.build()

    mapper  = SectionMapper(tree, pages)
    sections = mapper.map_sections()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from loguru import logger

# Local import — ToCEntry lives in the extractor module
from stair.pdf.extractor import ToCEntry


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class DocumentNode:
    """
    A node in the hierarchical document tree.

    For leaf nodes (no children), `text` and `end_page` are populated
    by SectionMapper after page extraction.
    """

    title: str
    level: int
    page: int                           # start page (1-indexed)
    end_page: int = 0                   # end page (populated by SectionMapper)
    text: str = ""                      # section text (populated by SectionMapper)
    parent_title: Optional[str] = None  # immediate parent chapter/section title
    children: list["DocumentNode"] = field(default_factory=list)
    source: str = "native"              # "native" | "heuristic"

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def is_leaf(self) -> bool:
        """True when this node has no children."""
        return len(self.children) == 0

    # ------------------------------------------------------------------ #
    # Serialisation                                                        #
    # ------------------------------------------------------------------ #

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        """Recursively serialise to a plain dict."""
        d: dict[str, Any] = {
            "title": self.title,
            "level": self.level,
            "page": self.page,
            "end_page": self.end_page,
            "parent_title": self.parent_title,
            "source": self.source,
            "children": [c.to_dict(include_text=include_text) for c in self.children],
        }
        if include_text:
            d["text"] = self.text
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentNode":
        """Reconstruct from a plain dict (e.g. loaded from JSON)."""
        node = cls(
            title=d["title"],
            level=d["level"],
            page=d["page"],
            end_page=d.get("end_page", 0),
            text=d.get("text", ""),
            parent_title=d.get("parent_title"),
            source=d.get("source", "native"),
        )
        node.children = [cls.from_dict(c) for c in d.get("children", [])]
        return node


@dataclass
class DocumentTree:
    """Root container for the full document hierarchy."""

    title: str
    total_pages: int
    children: list[DocumentNode] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        return {
            "title": self.title,
            "total_pages": self.total_pages,
            "metadata": self.metadata,
            "children": [c.to_dict(include_text=include_text) for c in self.children],
        }

    def leaf_sections(self) -> list[DocumentNode]:
        """Return all leaf nodes in document order (DFS pre-order)."""
        leaves: list[DocumentNode] = []
        self._collect_leaves(self.children, leaves)
        return leaves

    def _collect_leaves(
        self, nodes: list[DocumentNode], acc: list[DocumentNode]
    ) -> None:
        for node in nodes:
            if node.is_leaf:
                acc.append(node)
            else:
                self._collect_leaves(node.children, acc)


# ---------------------------------------------------------------------------
# HierarchyBuilder
# ---------------------------------------------------------------------------


class HierarchyBuilder:
    """
    Converts a flat list of ToCEntry objects into a DocumentTree.

    Parameters
    ----------
    toc_entries : list[ToCEntry]
        Output of PDFExtractor.extract_toc() — may be nested or flat.
    total_pages : int
        Total number of pages in the document (for end-page calculation).
    doc_title : str
        Root title of the document tree.
    metadata : dict
        Optional document-level metadata (author, creator, etc.).
    """

    def __init__(
        self,
        toc_entries: list[ToCEntry],
        total_pages: int,
        doc_title: str = "Document",
        metadata: dict | None = None,
    ) -> None:
        self.toc_entries = toc_entries
        self.total_pages = total_pages
        self.doc_title = doc_title
        self.metadata = metadata or {}

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def build(self) -> DocumentTree:
        """
        Build and return the full DocumentTree.

        Returns
        -------
        DocumentTree
            Root node containing all chapters, sections, subsections.
        """
        root_children = self._convert_entries(self.toc_entries, parent_title=None)
        self._assign_end_pages(root_children, self.total_pages)

        tree = DocumentTree(
            title=self.doc_title,
            total_pages=self.total_pages,
            children=root_children,
            metadata=self.metadata,
        )
        n_total = sum(1 for _ in self._iter_all(tree.children))
        n_leaves = len(tree.leaf_sections())
        logger.info(
            f"DocumentTree built — {len(root_children)} top-level nodes, "
            f"{n_total} total nodes, {n_leaves} leaf sections."
        )
        return tree

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _convert_entries(
        self,
        entries: list[ToCEntry],
        parent_title: Optional[str],
    ) -> list[DocumentNode]:
        """Recursively convert ToCEntry objects to DocumentNode objects."""
        nodes: list[DocumentNode] = []
        for entry in entries:
            node = DocumentNode(
                title=entry.title,
                level=entry.level,
                page=entry.page_number,
                parent_title=parent_title,
            )
            node.children = self._convert_entries(entry.children, parent_title=entry.title)
            nodes.append(node)
        return nodes

    def _assign_end_pages(
        self,
        nodes: list[DocumentNode],
        fallback_end: int,
    ) -> None:
        """
        Fill in end_page for every node.

        A node's end page is the page before its next sibling starts,
        or the document's last page if there is no sibling.
        Children are processed recursively after end_page is set.
        """
        for i, node in enumerate(nodes):
            # Sibling-based end page
            if i + 1 < len(nodes):
                node.end_page = nodes[i + 1].page - 1
            else:
                node.end_page = fallback_end

            # Clamp: end_page must be >= start page
            node.end_page = max(node.end_page, node.page)

            # Recurse for children
            if node.children:
                self._assign_end_pages(node.children, node.end_page)

    @staticmethod
    def _iter_all(nodes: list[DocumentNode]):
        """Yield every node recursively (generator)."""
        for node in nodes:
            yield node
            yield from HierarchyBuilder._iter_all(node.children)


# ---------------------------------------------------------------------------
# SectionMapper
# ---------------------------------------------------------------------------


class SectionMapper:
    """
    Maps leaf sections to their text content.

    Parameters
    ----------
    tree : DocumentTree
        Built by HierarchyBuilder.build().
    pages : list
        List of PageContent objects from PDFExtractor.extract_pages().
    """

    def __init__(self, tree: DocumentTree, pages: list) -> None:
        self.tree = tree
        # Build a page_number → text lookup for fast access
        self._page_text: dict[int, str] = {
            p.page_number: p.text for p in pages
        }

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def map_sections(self) -> list[DocumentNode]:
        """
        Populate `text` on every leaf DocumentNode.

        Returns
        -------
        list[DocumentNode]
            All leaf nodes with text, start_page, end_page filled in.
        """
        leaves = self.tree.leaf_sections()
        for leaf in leaves:
            leaf.text = self._extract_text(leaf.page, leaf.end_page)

        logger.info(f"SectionMapper: text extracted for {len(leaves)} leaf sections.")
        return leaves

    def map_all_nodes(self) -> None:
        """
        Populate `text` on ALL nodes (including non-leaf / chapter nodes).
        Useful for building a full document.json that includes chapter summaries.
        """
        for node in HierarchyBuilder._iter_all(self.tree.children):
            if not node.text:  # don't overwrite already-mapped leaves
                node.text = self._extract_text(node.page, node.end_page)

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _extract_text(self, start: int, end: int) -> str:
        """Concatenate page texts for pages [start, end] inclusive."""
        parts = []
        for pn in range(start, end + 1):
            t = self._page_text.get(pn, "")
            if t:
                parts.append(t)
        return "\n\n".join(parts)

    def sections_as_dicts(self) -> list[dict]:
        """Return leaf sections as a list of plain dicts (JSON-serialisable)."""
        return [leaf.to_dict() for leaf in self.tree.leaf_sections()]
