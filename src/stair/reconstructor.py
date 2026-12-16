"""
src/stair/reconstructor.py
──────────────────────────
Boundary-aware section text reconstruction for STAIR V4.

Solves the multi-section PDF page collision bug where 101 of 146 multi-section
pages had identical page-level text dumped onto every sibling section (105
duplicate groups across 230 sections).

Leaves original `data/processed/sections.json` untouched and outputs a clean
separately stored corpus (`data/processed/sections_reconstructed_v4.json`)
plus a detailed audit (`data/processed/reconstruction_audit_v4.json`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from src.stair.text_normalizer import TextNormalizer


def _build_heading_regex(title: str) -> re.Pattern[str]:
    """
    Build a flexible regex matching PDF-extracted headings where XeTeX/pypdf
    may drop spaces (e.g. '2.4.1 DerivativesandDifferentiation'), retain hyphens/colons,
    or prepend section numbering.
    """
    tokens = re.findall(r"[A-Za-z0-9]+", title)
    if not tokens:
        return re.compile(re.escape(title), re.IGNORECASE)
    # Allow spaces, hyphens, colons, or parentheses around tokens in PDF text
    body = r"[\s\-:–—(),]*".join(re.escape(tok) for tok in tokens)
    # Optional leading hierarchical numbering like '1.2.3 ' or '2.4 '
    pattern = rf"(?:^|\n)\s*(?:\d+(?:\.\d+)*\s*)?{body}\b"
    return re.compile(pattern, re.IGNORECASE)


def _find_all_heading_starts(text: str, title: str, search_from: int = 0) -> list[int]:
    """Find all character offsets of `title` heading in `text` starting at `search_from`."""
    regex = _build_heading_regex(title)
    starts: list[int] = []
    for match in regex.finditer(text, pos=search_from):
        start = match.start()
        if text[start : start + 1] == "\n":
            start += 1
        starts.append(start)
    return starts


def _find_heading_start(
    text: str,
    title: str,
    search_from: int = 0,
    occurrence: int = 0,
) -> Optional[int]:
    """Find the `occurrence`-th character offset of `title` heading in `text`."""
    starts = _find_all_heading_starts(text, title, search_from=search_from)
    if occurrence < len(starts):
        return starts[occurrence]
    return starts[0] if starts else None


def reconstruct_sections_corpus(
    sections_path: str | Path = "data/processed/sections.json",
    registry_path: str | Path = "data/datasets/section_registry.json",
    output_path: str | Path = "data/processed/sections_reconstructed_v4.json",
    audit_path: str | Path = "data/processed/reconstruction_audit_v4.json",
) -> dict[str, Any]:
    """
    Perform boundary-aware sibling trimming and text normalization across all
    sections without mutating `sections.json`.
    """
    sec_p = Path(sections_path)
    reg_p = Path(registry_path)
    out_p = Path(output_path)
    aud_p = Path(audit_path)

    raw_sections: list[dict[str, Any]] = json.loads(sec_p.read_text(encoding="utf-8"))
    registry: list[dict[str, Any]] = (
        json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else []
    )
    reg_by_idx = {r.get("index", i): r for i, r in enumerate(registry)}

    # Audit before-state duplicate groups
    before_groups: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(raw_sections):
        before_groups[s.get("text", "")].append(idx)
    before_dup_groups = [g for g in before_groups.values() if len(g) > 1]

    normalizer = TextNormalizer(raw_sections)
    reconstructed_records: list[dict[str, Any]] = []
    after_groups: dict[str, list[int]] = defaultdict(list)

    trimmed_count = 0
    leading_trimmed_count = 0
    trailing_trimmed_count = 0
    total_chars_before = 0
    total_chars_after = 0

    n_total = len(raw_sections)

    for idx, s in enumerate(raw_sections):
        reg = reg_by_idx.get(idx, {})
        sec_id = reg.get("section_id") or s.get("section_id") or f"sec_{idx + 1:04d}"
        title = s.get("title", "")
        chapter_title = reg.get("chapter_title") or s.get("parent_title") or title
        hierarchy_path = reg.get("hierarchy_path", [chapter_title, title])
        page = int(s.get("page", 1))
        end_page = int(s.get("end_page", page))
        orig_text = s.get("text", "")
        total_chars_before += len(orig_text)

        start_idx = 0
        end_idx = len(orig_text)
        removed_siblings: list[str] = []

        # Count how many immediately preceding siblings share the exact same title and page span
        same_title_occurrence = 0
        for prev_i in range(idx - 1, max(-1, idx - 6), -1):
            prev_sec = raw_sections[prev_i]
            if int(prev_sec.get("page", 0)) == page and prev_sec.get("title", "") == title:
                same_title_occurrence += 1
            elif int(prev_sec.get("page", 0)) < page:
                break

        # Trim preceding sibling / chapter intro if our heading appears within the text
        heading_pos = _find_heading_start(
            orig_text, title, search_from=0, occurrence=same_title_occurrence
        )
        if heading_pos is not None and 0 < heading_pos < int(len(orig_text) * 0.92):
            if heading_pos > 30:
                start_idx = heading_pos
                leading_trimmed_count += 1
                if idx > 0 and raw_sections[idx - 1].get("end_page", 0) >= page:
                    removed_siblings.append(
                        f"Preceding: {raw_sections[idx - 1].get('title', 'Previous Section')}"
                    )
                elif chapter_title and chapter_title != title:
                    removed_siblings.append(f"Preceding Intro: {chapter_title}")

        # Trim trailing sibling headings that start on our end_page (or overlap)
        earliest_next_pos: Optional[int] = None
        earliest_next_title: Optional[str] = None
        for lookahead in range(idx + 1, min(n_total, idx + 6)):
            nxt = raw_sections[lookahead]
            nxt_page = int(nxt.get("page", 0))
            if nxt_page > end_page:
                break
            if nxt_page >= page:
                nxt_pos = _find_heading_start(
                    orig_text,
                    nxt.get("title", ""),
                    search_from=start_idx + 20,
                    occurrence=0,
                )
                if nxt_pos is not None and nxt_pos > start_idx + 20:
                    if earliest_next_pos is None or nxt_pos < earliest_next_pos:
                        earliest_next_pos = nxt_pos
                        earliest_next_title = nxt.get("title", "")

        if earliest_next_pos is not None and earliest_next_pos < end_idx:
            end_idx = earliest_next_pos
            trailing_trimmed_count += 1
            if earliest_next_title:
                removed_siblings.append(f"Trailing: {earliest_next_title}")

        isolated_raw = orig_text[start_idx:end_idx].strip()
        if not isolated_raw:
            isolated_raw = orig_text.strip()

        was_trimmed = (start_idx > 0) or (end_idx < len(orig_text))
        if was_trimmed:
            trimmed_count += 1

        normalized_clean = normalizer.normalize_text(isolated_raw)
        total_chars_after += len(isolated_raw)

        record = {
            "section_id": sec_id,
            "index": idx,
            "title": title,
            "chapter_title": chapter_title,
            "parent_title": s.get("parent_title"),
            "hierarchy_path": hierarchy_path,
            "page": page,
            "end_page": end_page,
            "original_char_count": len(orig_text),
            "reconstructed_char_count": len(isolated_raw),
            "normalized_char_count": len(normalized_clean),
            "removed_chars": max(0, len(orig_text) - len(isolated_raw)),
            "was_trimmed": was_trimmed,
            "removed_siblings": removed_siblings,
            "reconstructed_text": isolated_raw,
            "normalized_text": normalized_clean,
            "reconstruction_status": (
                "Batch Reconstructed (V4)" if was_trimmed else "Clean Single-Section Span"
            ),
        }
        reconstructed_records.append(record)
        after_groups[normalized_clean].append(idx)

    after_dup_groups = [g for g in after_groups.values() if len(g) > 1]

    audit_summary = {
        "total_sections": n_total,
        "sections_trimmed": trimmed_count,
        "leading_trims": leading_trimmed_count,
        "trailing_trims": trailing_trimmed_count,
        "before_duplicate_groups": len(before_dup_groups),
        "before_sections_in_duplicates": sum(len(g) for g in before_dup_groups),
        "after_duplicate_groups": len(after_dup_groups),
        "after_sections_in_duplicates": sum(len(g) for g in after_dup_groups),
        "total_chars_before": total_chars_before,
        "total_chars_after": total_chars_after,
        "total_sibling_chars_removed": max(0, total_chars_before - total_chars_after),
        "remaining_duplicate_titles": [
            [raw_sections[i]["title"] for i in grp] for grp in after_dup_groups[:15]
        ],
    }

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(reconstructed_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    aud_p.write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        f"V4 reconstruction complete: trimmed {trimmed_count}/{n_total} sections; "
        f"duplicate groups {len(before_dup_groups)} -> {len(after_dup_groups)}"
    )
    return audit_summary
