"""
src/stair/dataset_builder.py
────────────────────────────
STAIR Dataset Builder: Generates grounded, natural, diverse query-to-leaf-section
training, validation, and testing datasets from the textbook Table of Contents
and extracted/normalized content.

Key Features:
1. Natural Student-Style Questions: Extracts subjects, predicates, terms, and
   causal/comparative clauses to form genuine questions without leaking
   section or chapter titles via meta-framing.
2. Separate Source Text Validation: Uses `sections_normalized.json` (while
   keeping original `sections.json` intact) and strictly rejects any sentence
   with residual PDF/XeTeX extraction corruption.
3. Strict Answer Grounding: Verifies verbatim presence in the source section,
   valid page ranges, and lexical answerability overlap between question and
   supporting context.
4. Balanced Stratified Splitting: Splits within each eligible section (70/10/20)
   so all 5 question types appear in train, validation, and test splits, every
   eligible section is represented in training, and 0 questions leak across splits.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from src.stair.text_normalizer import VALID_LONG_WORDS, TextNormalizer


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "what", "which", "where", "when", "why", "how", "who", "whom", "whose",
    "does", "do", "did", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "can", "could", "will", "would", "should", "may",
    "might", "must", "shall", "the", "a", "an", "and", "or", "but", "if",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "than", "that", "this", "these", "those", "their", "there",
    "they", "them", "its", "it", "such", "other", "more", "most", "some",
    "between", "during", "when", "used", "using", "based", "given", "called",
    "known", "mean", "refer", "refers", "defined", "differ", "compare",
    "role", "purpose", "reason", "mechanism", "property", "happens",
    "principle", "advantage", "difference", "trade", "off", "practice",
    "context", "deep", "learning", "neural", "network", "networks", "model",
}

_CAMEL_WHITELIST = {
    "PyTorch", "TensorFlow", "MXNet", "Gluon", "ResNet", "LeNet", "AlexNet",
    "DenseNet", "GoogLeNet", "MobileNet", "NiN", "VGG", "ReLU", "LeakyReLU",
    "PReLU", "GeLU", "SoftMax", "Conv2D", "MaxPool2D", "BatchNorm", "LayerNorm",
    "DropOut", "AutoGrad", "NumPy", "SciPy", "DataLoader", "ImageNet",
    "FashionMNIST", "CIFAR", "Word2Vec", "GloVe", "FastText", "Seq2Seq",
    "Transformer", "BERT", "GPT", "AdaGrad", "RMSProp", "AdaDelta", "AdamW",
    "MovieLens", "GitHub", "LaTeX", "XeTeX", "CUDA", "cuDNN",
}

_META_LEAK_RE = re.compile(
    r"\b(as presented in|according to|discussed in|as explained in|"
    r"as described in|as stated in|this section|this chapter|this book)\b",
    re.I,
)


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class STAIRExample:
    """A single query-to-leaf-section example for STAIR."""

    question_id: str
    question: str
    target_section_id: str
    target_section_title: str
    chapter_title: str
    source_pages: list[int]
    question_type: str
    gold_answer: str
    supporting_context: str
    split: str = "train"
    hierarchy_path: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary representation matching required schema."""
        return {
            "question_id": self.question_id,
            "question": self.question,
            "query": self.question,
            "target_section_id": self.target_section_id,
            "target_section_title": self.target_section_title,
            "gold_section_id": self.target_section_id,
            "gold_section_title": self.target_section_title,
            "chapter_title": self.chapter_title,
            "source_pages": self.source_pages,
            "question_type": self.question_type,
            "gold_answer": self.gold_answer,
            "supporting_context": self.supporting_context,
            "split": self.split,
            "hierarchy_path": self.hierarchy_path,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "STAIRExample":
        """Deserialize from dictionary."""
        return cls(
            question_id=d["question_id"],
            question=d.get("question") or d.get("query", ""),
            target_section_id=d.get("target_section_id") or d.get("gold_section_id", ""),
            target_section_title=d.get("target_section_title") or d.get("gold_section_title", ""),
            chapter_title=d.get("chapter_title", ""),
            source_pages=list(d.get("source_pages", [])),
            question_type=d.get("question_type", "factual"),
            gold_answer=d.get("gold_answer", ""),
            supporting_context=d.get("supporting_context", ""),
            split=d.get("split", "train"),
            hierarchy_path=list(d.get("hierarchy_path", [])),
        )


# ---------------------------------------------------------------------------
# ToC Serializer
# ---------------------------------------------------------------------------


class ToCSerializer:
    """
    Serializes Table of Contents structures into clean textual representations
    formatted for model prompts.
    """

    @staticmethod
    def generate_compact_aliases(
        count: int,
        tokenizer: Optional[Any] = None,
    ) -> list[str]:
        """
        Generate `count` deterministic, non-word single-BPE-token (when tokenizer is
        supplied) short aliases (e.g. 'AA', 'AB', ...) for leaf sections.
        """
        bad_acronyms = {
            "IN", "ON", "AT", "TO", "IS", "OR", "OF", "AS", "BY", "IT", "AN",
            "WE", "HE", "SO", "NO", "UP", "DO", "GO", "ME", "MY", "US", "IF",
            "BE", "AI", "ML", "DL", "NN", "CV", "RL", "QA", "ID", "IO", "OS",
            "VS", "OK", "AM", "PM", "TV", "AD", "EX", "EG", "IE", "ET", "AL",
            "RE", "OH", "AH", "HA", "HI", "OX", "AX", "NA", "YO", "YA", "UM",
            "EH", "GPU", "CPU", "CNN", "RNN", "NLP", "SVM", "SGD", "MSE", "RGB",
            "VGG", "SSD", "RAM", "FFT", "SVD", "PCA", "API", "CLI", "SDK", "PDF",
            "TOC", "LLM", "RAG", "PEFT",
        }
        vowels = set("AEIOUaeiou")
        candidates: list[str] = []

        def _is_one_space_token(s: str) -> bool:
            if tokenizer is None:
                return True
            ids = tokenizer.encode(" " + s, add_special_tokens=False)
            return len(ids) == 1 and tokenizer.decode(ids) == " " + s

        for c1 in string.ascii_uppercase:
            for c2 in string.ascii_uppercase + string.ascii_lowercase:
                s = c1 + c2
                if s.upper() in bad_acronyms:
                    continue
                if c2.isupper() or s[0] not in vowels:
                    if s not in candidates and _is_one_space_token(s):
                        candidates.append(s)
                        if len(candidates) >= count:
                            return candidates

        for c1 in "BDFGHJKLMNPQRSTVWXZ":
            for c2 in "BCDFGHJKLMNPQRSTVWXZ":
                for c3 in "BCDFGHJKLMNPQRSTVWXZ":
                    s = c1 + c2 + c3
                    if s in bad_acronyms:
                        continue
                    if s not in candidates and _is_one_space_token(s):
                        candidates.append(s)
                        if len(candidates) >= count:
                            return candidates

        # Fallback if tokenizer filtered heavily
        idx = 1
        while len(candidates) < count:
            s = f"S{idx:03d}"
            if s not in candidates:
                candidates.append(s)
            idx += 1
        return candidates[:count]

    @classmethod
    def build_section_alias_map(
        cls,
        registry_path: str | Path = "data/datasets/section_registry.json",
        output_path: Optional[str | Path] = "data/datasets/section_alias_map.json",
        tokenizer: Optional[Any] = None,
    ) -> dict[str, Any]:
        """
        Build deterministic 1-to-1 alias <-> canonical section_id mapping ordered by leaf index.
        """
        reg_p = Path(registry_path)
        reg_records = json.loads(reg_p.read_text(encoding="utf-8"))
        reg_records = sorted(reg_records, key=lambda r: r.get("index", 0))

        aliases = cls.generate_compact_aliases(len(reg_records), tokenizer=tokenizer)
        alias_to_id: dict[str, str] = {}
        id_to_alias: dict[str, str] = {}

        for alias, rec in zip(aliases, reg_records):
            sid = rec["section_id"]
            alias_to_id[alias] = sid
            id_to_alias[sid] = alias

        payload = {
            "total_sections": len(reg_records),
            "alias_to_id": alias_to_id,
            "id_to_alias": id_to_alias,
            "aliases_in_order": aliases,
        }
        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    @staticmethod
    def to_compact_outline(
        toc_data: dict[str, Any] | list[dict[str, Any]],
        aliases_in_order: Optional[list[str]] = None,
        id_to_alias: Optional[dict[str, str]] = None,
        include_pages: bool = True,
    ) -> str:
        """
        Serialize complete ToC hierarchy into a token-compact indented outline (8k-10k Qwen tokens):
        - Non-leaf node: '<indent><page> <title>:'
        - Sibling leaves: '<indent><page1> <alias1> <title1>;<page2> <alias2> <title2>'
        Preserves all hierarchy nodes, leaf IDs via aliases, titles, pages, and parent-child structure.
        """
        children = toc_data.get("children", []) if isinstance(toc_data, dict) else toc_data
        lines: list[str] = []
        leaf_counter = [0]

        def _next_alias(node: dict[str, Any]) -> str:
            idx = leaf_counter[0]
            leaf_counter[0] += 1
            if aliases_in_order and idx < len(aliases_in_order):
                return aliases_in_order[idx]
            sid = node.get("section_id")
            if id_to_alias and sid and sid in id_to_alias:
                return id_to_alias[sid]
            return f"S{idx + 1:03d}"

        def _walk(nodes: list[dict[str, Any]], depth: int) -> None:
            pref = "  " * depth if depth > 0 else ""
            leaf_buf: list[str] = []

            def _flush_leaves() -> None:
                if leaf_buf:
                    lines.append(pref + ";".join(leaf_buf))
                    leaf_buf.clear()

            for node in nodes:
                title = node.get("title", "").strip().replace(";", ",")
                page = node.get("page", 0)
                c_list = node.get("children", [])
                if not c_list:
                    alias = _next_alias(node)
                    entry = f"{page} {alias} {title}" if include_pages else f"{alias} {title}"
                    leaf_buf.append(entry)
                else:
                    _flush_leaves()
                    hdr = f"{pref}{page} {title}:" if include_pages else f"{pref}{title}:"
                    lines.append(hdr)
                    _walk(c_list, depth + 1)

            _flush_leaves()

        _walk(children, 0)
        return "\n".join(lines)

    @staticmethod
    def parse_compact_outline(compact_text: str) -> list[dict[str, Any]]:
        """
        Parse compact outline back into flat node list with depth, parent_title,
        page, alias, and title for structural verification.
        """
        parsed: list[dict[str, Any]] = []
        parent_stack: list[tuple[int, str]] = []

        for raw_line in compact_text.splitlines():
            if not raw_line.strip():
                continue
            leading_spaces = len(raw_line) - len(raw_line.lstrip(" "))
            depth = leading_spaces // 2
            content = raw_line.strip()

            while parent_stack and parent_stack[-1][0] >= depth:
                parent_stack.pop()
            parent_title = parent_stack[-1][1] if parent_stack else None

            if content.endswith(":") and ";" not in content:
                hdr = content[:-1].strip()
                m = re.match(r"^(\d+)\s+(.+)$", hdr)
                page, title = (int(m.group(1)), m.group(2).strip()) if m else (0, hdr)
                parsed.append({
                    "depth": depth,
                    "is_leaf": False,
                    "page": page,
                    "alias": None,
                    "title": title,
                    "parent_title": parent_title,
                })
                parent_stack.append((depth, title))
            else:
                for item in content.split(";"):
                    item_s = item.strip()
                    m = re.match(r"^(\d+)\s+(\S+)\s+(.+)$", item_s)
                    if m:
                        parsed.append({
                            "depth": depth,
                            "is_leaf": True,
                            "page": int(m.group(1)),
                            "alias": m.group(2),
                            "title": m.group(3).strip(),
                            "parent_title": parent_title,
                        })
        return parsed

    @staticmethod
    def to_indented_outline(
        toc_data: dict[str, Any] | list[dict[str, Any]],
        include_pages: bool = True,
        include_section_ids: bool = True,
        section_id_map: Optional[dict[str, str]] = None,
        max_depth: int = 4,
    ) -> str:
        """
        Format hierarchical ToC into an indented markdown bullet list:
        - Chapter Title (p. 35)
          - Section Title [sec_0005_data] (p. 38)
        """
        lines: list[str] = []
        children = (
            toc_data.get("children", [])
            if isinstance(toc_data, dict)
            else toc_data
        )

        def _traverse(nodes: list[dict[str, Any]], depth: int) -> None:
            if depth > max_depth:
                return
            for node in nodes:
                title = node.get("title", "").strip()
                page = node.get("page", 0)
                sec_id = node.get("section_id")
                if not sec_id and section_id_map:
                    sec_id = section_id_map.get((title, page)) or section_id_map.get(title)

                indent = "  " * depth
                parts = [f"{indent}- {title}"]
                if include_section_ids and sec_id:
                    parts.append(f" [{sec_id}]")
                if include_pages and page:
                    parts.append(f" (p. {page})")

                lines.append("".join(parts))

                c_list = node.get("children", [])
                if c_list:
                    _traverse(c_list, depth + 1)

        _traverse(children, 0)
        return "\n".join(lines)

    @staticmethod
    def to_leaf_catalog(
        sections: list[dict[str, Any]],
        include_chapter: bool = True,
        include_pages: bool = True,
    ) -> str:
        """
        Format flat leaf sections catalog:
        [sec_0005_data] Chapter: Introduction | Section: Data (p. 38-39)
        """
        lines: list[str] = []
        for s in sections:
            sec_id = s.get("section_id", "")
            title = s.get("title", "")
            ch = s.get("chapter_title", "")
            p_start = s.get("page", 0)
            p_end = s.get("end_page", p_start)

            parts = [f"[{sec_id}] "]
            if include_chapter and ch:
                parts.append(f"Chapter: {ch} | ")
            parts.append(f"Section: {title}")
            if include_pages and p_start:
                if p_end and p_end > p_start:
                    parts.append(f" (pp. {p_start}-{p_end})")
                else:
                    parts.append(f" (p. {p_start})")
            lines.append("".join(parts))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# STAIR Dataset Builder
# ---------------------------------------------------------------------------


_KNOWN_GLUED = {
    "machinelearning", "deeplearning", "notethat", "inour", "wecan", "itis",
    "thisis", "forexample", "letalone", "aswe", "tothat", "neuralnetwork",
    "neuralnetworks", "gradientdescent", "linearregression", "crossentropy",
    "batchnormalization", "weightdecay", "datascience", "computervision",
    "itthen", "thefirst", "thereare", "inthe", "ofthe", "tothe", "onthe",
}


class STAIRDatasetBuilder:
    """
    Orchestrates dataset generation, linguistic categorization,
    strict grounding verification, and balanced splitting for STAIR.
    """

    DEF_RE = re.compile(
        r"\b(is defined as|defined as|refers to|is called|are called|known as|denotes|stands for|"
        r"is a technique|is a method|is an algorithm|is a model|is a function|is a process|"
        r"is a framework|is an architecture|is a type of|is the ratio of|"
        r"is a way to|is a measure of|is a generalization of|is a special case of|"
        r"is a popular|is a common|is a standard|is a simple|is an important)\b",
        re.I,
    )

    CMP_RE = re.compile(
        r"\b(unlike|in contrast to|whereas|compared to|compared with|rather than|on the other hand|"
        r"difference between|advantage over|instead of|similar to|trade-off|outperforms|"
        r"faster than|better than|more than|less than|as opposed to|differs from)\b",
        re.I,
    )

    REA_RE = re.compile(
        r"\b(because|therefore|in order to|leads to|results in|prevents|allows us to|so that|"
        r"determines|causes|depends on|requires|hence|thus|consequently|ensures|avoids)\b",
        re.I,
    )

    CON_RE = re.compile(
        r"\b(works by|designed to|concept|purpose|objective|principle|fundamental|intuitively|"
        r"enables|helps|essential|crucial|underlying|intuition|mechanism)\b",
        re.I,
    )

    def __init__(
        self,
        sections_path: str | Path = "data/processed/sections.json",
        toc_path: str | Path = "data/processed/toc.json",
        registry_path: str | Path = "data/datasets/section_registry.json",
        normalized_sections_path: str | Path = "data/processed/sections_normalized.json",
    ) -> None:
        self.sections_path = Path(sections_path)
        self.toc_path = Path(toc_path)
        self.registry_path = Path(registry_path)
        self.normalized_sections_path = Path(normalized_sections_path)

        self.sections: list[dict[str, Any]] = []
        self.toc_data: dict[str, Any] = {}
        self.section_id_map: dict[str, str] = {}
        self.id_to_section: dict[str, dict[str, Any]] = {}
        self.id_to_normalized: dict[str, str] = {}

        self._load_data()

    def _load_data(self) -> None:
        """Load sections, optional normalized text, and Table of Contents."""
        if not self.sections_path.exists():
            raise FileNotFoundError(f"Sections file not found: {self.sections_path}")
        if not self.toc_path.exists():
            raise FileNotFoundError(f"TOC file not found: {self.toc_path}")

        self.sections = json.loads(self.sections_path.read_text(encoding="utf-8"))
        self.toc_data = json.loads(self.toc_path.read_text(encoding="utf-8"))

        registry_records: list[dict[str, Any]] = []
        if self.registry_path.exists():
            try:
                registry_records = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except Exception:
                registry_records = []

        reg_map = {r.get("index", i): r.get("section_id") for i, r in enumerate(registry_records)}

        for idx, s in enumerate(self.sections):
            sec_id = s.get("section_id") or reg_map.get(idx)
            if not sec_id:
                slug = re.sub(r"[^a-z0-9]+", "_", s.get("title", "").lower()).strip("_")[:36]
                sec_id = f"sec_{idx + 1:04d}_{slug or 'section'}"
            s["section_id"] = sec_id
            self.section_id_map[s["title"]] = sec_id
            self.id_to_section[sec_id] = s

        # Load separately normalized text if available, otherwise compute in-memory without mutating sections
        if self.normalized_sections_path.exists():
            norm_records = json.loads(self.normalized_sections_path.read_text(encoding="utf-8"))
            for nr in norm_records:
                if "section_id" in nr and "normalized_text" in nr:
                    self.id_to_normalized[nr["section_id"]] = nr["normalized_text"]
        else:
            normalizer = TextNormalizer(self.sections)
            for s in self.sections:
                self.id_to_normalized[s["section_id"]] = normalizer.normalize_text(s.get("text", ""))

        logger.info(
            f"STAIRDatasetBuilder loaded {len(self.sections)} leaf sections and TOC "
            f"({len(self.toc_data.get('children', []))} chapters)."
        )

    def get_serialized_toc(self, format_type: str = "indented") -> str:
        """Return serialized Table of Contents for prompt context."""
        if format_type == "catalog":
            return ToCSerializer.to_leaf_catalog(self.sections)
        return ToCSerializer.to_indented_outline(
            self.toc_data,
            include_pages=True,
            include_section_ids=True,
            section_id_map=self.section_id_map,
        )

    @staticmethod
    def _is_clean_sentence(s: str) -> bool:
        """
        Strict sentence quality gate: rejects corrupted XeTeX glued tokens,
        missing punctuation spaces, code fragments, and meta-references.
        """
        words = s.split()
        if not (8 <= len(words) <= 55):
            return False
        if not (s[0].isupper() and s.endswith(".")):
            return False
        # Reject code / math / URL noise
        if any(ch in s for ch in ("=", "{", "}", "[", "]", "`", "\\", "_", "|", "<", ">")):
            return False
        if "http" in s.lower() or "Fig." in s or "Section " in s or "Table " in s:
            return False
        # Reject missing space after comma/semicolon
        if re.search(r"[A-Za-z][,;][A-Za-z]", s):
            return False
        # Reject camelCase gluing outside known technical identifiers
        for tok in re.findall(r"\b[A-Za-z0-9]+\b", s):
            low = tok.lower()
            if low in _KNOWN_GLUED:
                return False
            if re.search(r"[a-z][A-Z]", tok) and tok not in _CAMEL_WHITELIST:
                return False
            if len(tok) >= 18 and low not in VALID_LONG_WORDS:
                return False
        # Reject context-dependent openings
        if re.match(
            r"^(And|But|So|Or|Yet|However|Moreover|Furthermore|Therefore|Thus|Hence|"
            r"Next|First|Second|Third|Finally|Instead|This|These|Those|That|It|They|"
            r"Such|Here|Note that|Recall that|Similarly|Conversely|Specifically)\b",
            s,
        ):
            return False
        avg_wl = sum(len(w) for w in words) / len(words)
        if not (3.6 <= avg_wl <= 7.2):
            return False
        return True

    @classmethod
    def _extract_clean_sentences(cls, text: str) -> list[str]:
        """Extract clean, grammatical, uncorrupted prose sentences verbatim from text."""
        lines: list[str] = []
        for ln in text.splitlines():
            ln_s = ln.strip()
            if not ln_s:
                continue
            if re.match(r"^\d+(\.\d+)*\s+", ln_s):
                continue
            if any(
                ln_s.startswith(p)
                for p in ("def ", "class ", "import ", "from ", ">>>", "@save", "return ", "self.")
            ):
                continue
            lines.append(ln_s)

        joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
        raw = re.split(r"(?<=[.!?])\s+", joined)
        return [s.strip() for s in raw if cls._is_clean_sentence(s.strip())]

    @staticmethod
    def _extract_subject_phrase(sent: str) -> Optional[str]:
        """Extract a clean noun-phrase subject or topic from a declarative sentence."""
        # Pattern 1: Standard NP + verb
        m = re.match(
            r"^(?:In\s+[^,]{3,35},\s+|For\s+[^,]{3,35},\s+)?(?:A |An |The )?"
            r"([A-Za-z][A-Za-z0-9\-\s]{2,45}?)\s+"
            r"(?:is|are|was|were|can|will|may|might|must|should|has|have|had|"
            r"uses|use|updates|update|computes|compute|calculates|calculate|"
            r"reduces|reduce|improves|improve|prevents|prevent|enables|enable|"
            r"allows|allow|works|work|requires|require|maps|map|learns|learn|"
            r"provides|provide|represents|represent|estimates|estimate|minimizes|minimize|"
            r"maximizes|maximize|generates|generate|extracts|extract|predicts|predict|"
            r"applies|apply|combines|combine|transforms|transform|measures|measure|"
            r"takes|take|returns|return|outputs|output|produces|produce|gives|give|"
            r"helps|help|leads|lead|results|result|depends|depend|determines|determine|"
            r"performs|perform|handles|handle|processes|process|trains|train|optimizes|optimize|"
            r"approximates|approximate|converges|converge|generalizes|generalize)\b",
            sent,
        )
        if m:
            subj = m.group(1).strip(" ,.;:")
            bad_starts = (
                "while ", "although ", "though ", "aside ", "instead ", "because ",
                "since ", "unless ", "until ", "note ", "some ", "many ", "several ",
                "other ", "each ", "both ", "any ", "all ", "however ", "moreover ",
                "when ", "if ", "where ", "once ", "after ", "before ", "contents ",
                "we ", "they ", "you ", "what ", "even ", "your ", "our ",
            )
            bad_exact = {
                "we", "they", "you", "it", "this", "that", "one", "there", "each",
                "both", "many", "some", "most", "all", "others", "note", "aside",
                "when", "if", "where", "here", "then",
            }
            low_s = subj.lower()
            if (
                4 <= len(subj) <= 45
                and not any(ch.isdigit() for ch in subj)
                and low_s not in bad_exact
                and not low_s.startswith(bad_starts)
                and not low_s.endswith((" that", " which", " who", " where", " you", " we"))
            ):
                return subj

        # Pattern 2: "We can use/apply/train/compute <NP>"
        m2 = re.match(
            r"^We\s+(?:can\s+|often\s+|typically\s+|usually\s+|also\s+)*"
            r"(?:use|apply|compute|calculate|train|optimize|estimate|define|represent|"
            r"express|measure|minimize|maximize|implement|evaluate|obtain|construct)\s+"
            r"(?:a |an |the )?([A-Za-z][A-Za-z0-9\-\s]{3,42}?)(?:\s+(?:to|by|for|with|in|of|that|which|as)|[,.;])",
            sent,
        )
        if m2:
            obj = m2.group(1).strip(" ,.;:")
            if 4 <= len(obj) <= 45 and obj.lower() not in {"it", "this", "that", "them", "one"}:
                return obj

        # Pattern 3: "To <verb> <NP>, ..."
        m3 = re.match(
            r"^To\s+[a-z]+\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9\-\s]{3,40}?)(?:,|\s+(?:we|one|you|it))",
            sent,
        )
        if m3:
            obj = m3.group(1).strip(" ,.;:")
            if 4 <= len(obj) <= 45:
                return obj

        return None

    @staticmethod
    def _extract_defined_term(sent: str) -> Optional[str]:
        """Extract the actual defined term from definition-style sentences."""
        m = re.search(
            r"\b(?:is called|are called|known as)\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9 \-]{2,40}?)(?:[.,;]|$)",
            sent,
            re.I,
        )
        if m:
            t = m.group(1).strip()
            if len(t) >= 3 and t.lower() not in {"it", "this", "that", "one"}:
                return t
        m = re.match(
            r"^(?:In\s+[^,]{3,30},\s+)?(?:A |An |The )?([A-Za-z][A-Za-z0-9 \-]{2,42}?)\s+"
            r"(?:is defined as|refers to|denotes|is a technique|is a method|is an algorithm|"
            r"is a model|is a function|is a process|is a framework|is an architecture|is a type of|"
            r"is a way to|is a measure of|is a generalization of|is a special case of|"
            r"is a popular|is a common|is a standard|is a simple|is an important)\b",
            sent,
            re.I,
        )
        if m:
            t = m.group(1).strip()
            if len(t) >= 3 and t.lower() not in {"it", "this", "that", "one"}:
                return t
        return None

    @staticmethod
    def _extract_compared_target(sent: str) -> Optional[str]:
        """Extract the contrasted concept after 'unlike', 'compared to', 'instead of', etc."""
        m = re.search(
            r"\b(?:unlike|compared to|compared with|rather than|instead of|in contrast to|as opposed to)\s+"
            r"(?:a |an |the )?([A-Za-z][A-Za-z0-9\-\s]{3,40}?)(?:[,.;]|\bthat\b|\bwhich\b|$)",
            sent,
            re.I,
        )
        if m:
            c = m.group(1).strip(" ,.;:")
            if len(c) >= 4 and c.lower() not in {"it", "this", "that", "one"}:
                return c
        return None

    @staticmethod
    def _content_words(text: str) -> set[str]:
        return {
            w.lower()
            for w in re.findall(r"[A-Za-z]{4,}", text)
            if w.lower() not in _STOPWORDS
        }

    @classmethod
    def _is_answerable(cls, question: str, answer: str, context: str, sec_title: str) -> bool:
        """
        Strict Issue 2 & Issue 4 gate:
        1. Rejects meta-framing / artificial section-title repetition.
        2. Requires genuine lexical overlap between question content words and answer/context.
        """
        if _META_LEAK_RE.search(question):
            return False
        # Reject artificial repetition like "In Preface, ... Preface"
        if sec_title and len(sec_title) > 3:
            occurrences = len(re.findall(re.escape(sec_title), question, re.I))
            if occurrences >= 2:
                return False

        q_words = cls._content_words(question)
        c_words = cls._content_words(f"{answer} {context}")
        if not q_words or not c_words:
            return False

        overlap = q_words & c_words
        if len(overlap) < 1:
            return False
        if len(q_words) >= 3 and (len(overlap) / len(q_words)) < 0.30:
            return False
        return True

    @staticmethod
    def _normalize_q(q: str) -> str:
        return re.sub(r"[^a-z0-9\s]", "", q.lower()).strip()

    @classmethod
    def _is_near_duplicate(cls, q_tokens: set[str], existing_token_sets: list[set[str]], threshold: float = 0.78) -> bool:
        if not q_tokens:
            return True
        for prev in existing_token_sets:
            union = q_tokens | prev
            if union and (len(q_tokens & prev) / len(union)) >= threshold:
                return True
        return False

    def _build_natural_question(
        self,
        sent: str,
        q_type: str,
        variant_idx: int,
    ) -> Optional[str]:
        """
        Construct a natural, student-style question from `sent` without leaking
        chapter or section titles.
        """
        subj = self._extract_subject_phrase(sent)

        if q_type == "definition":
            term = self._extract_defined_term(sent)
            if not term:
                return None
            templates = [
                f"What does {term} refer to?",
                f"How is {term} defined?",
                f"What is meant by {term}?",
                f"How can {term} be characterized?",
            ]
            return templates[variant_idx % len(templates)]

        if q_type == "comparison":
            other = self._extract_compared_target(sent)
            if subj and other and subj.lower() != other.lower():
                templates = [
                    f"How does {subj} differ from {other}?",
                    f"What is the advantage or trade-off of {subj} compared to {other}?",
                    f"Why might {subj} be chosen instead of {other}?",
                ]
                return templates[variant_idx % len(templates)]
            if subj:
                templates = [
                    f"How does {subj} compare against alternative approaches?",
                    f"What trade-offs are associated with {subj}?",
                ]
                return templates[variant_idx % len(templates)]
            return None

        if q_type == "reasoning":
            if not subj:
                return None
            m_cause = re.search(r"\bbecause\s+([^.;]{8,60})", sent, re.I)
            m_goal = re.search(r"\bin order to\s+([^.;]{8,55})", sent, re.I)
            m_prev = re.search(r"\b(prevents|avoids|reduces)\s+(?:the\s+)?([^.;]{5,45})", sent, re.I)
            if m_goal:
                goal = m_goal.group(1).strip()
                return f"Why is {subj} used to {goal}?"
            if m_prev:
                verb, target = m_prev.group(1).lower(), m_prev.group(2).strip()
                return f"How does {subj} help {verb.rstrip('s')} {target}?"
            if m_cause:
                templates = [
                    f"Why does {subj} behave this way?",
                    f"What is the underlying reason for how {subj} operates?",
                ]
                return templates[variant_idx % len(templates)]
            templates = [
                f"Why is {subj} important in this context?",
                f"What motivates the design or use of {subj}?",
            ]
            return templates[variant_idx % len(templates)]

        if q_type == "conceptual":
            if not subj:
                return None
            templates = [
                f"How does {subj} work?",
                f"What is the core mechanism behind {subj}?",
                f"What role does {subj} play during computation or learning?",
                f"How does {subj} function conceptually?",
            ]
            return templates[variant_idx % len(templates)]

        # Factual
        m_when = re.match(r"^When\s+([^,]{8,60}),\s+", sent, re.I)
        if m_when:
            cond = m_when.group(1).strip()
            return f"What happens when {cond}?"
        if subj:
            templates = [
                f"What key property holds for {subj}?",
                f"What does {subj} do?",
                f"How is {subj} structured or applied?",
                f"What specific behavior is exhibited by {subj}?",
            ]
            return templates[variant_idx % len(templates)]
        return None

    def generate_examples(
        self,
        min_section_chars: int = 150,
        max_questions_per_section: int = 5,
        total_target: Optional[int] = None,
    ) -> tuple[list[STAIRExample], dict[str, Any]]:
        """
        Generate natural, strictly grounded question-to-section examples across
        all 5 categories. Returns `(examples, generation_stats)`.
        """
        examples: list[STAIRExample] = []
        seen_q_norms: set[str] = set()
        token_sets: list[set[str]] = []

        rejected_counts: Counter[str] = Counter()
        skip_chapters = {"Python Module Index", "Index"}

        for idx, sec in enumerate(self.sections):
            ch_title = sec.get("chapter_title") or sec.get("parent_title") or sec.get("title", "")
            sec_title = sec.get("title", "")
            if sec_title in skip_chapters or ch_title in skip_chapters:
                rejected_counts["skipped_index_section"] += 1
                continue

            raw_text = sec.get("text", "").strip()
            norm_text = self.id_to_normalized.get(sec["section_id"], raw_text)
            if len(norm_text) < min_section_chars:
                rejected_counts["insufficient_content"] += 1
                continue

            sec_id = sec["section_id"]
            p_start = sec.get("page", 1)
            p_end = sec.get("end_page", p_start)
            pages = list(range(p_start, p_end + 1)) if p_end >= p_start else [p_start]
            path = sec.get("hierarchy_path", [ch_title, sec_title])

            sents = self._extract_clean_sentences(norm_text)
            if not sents:
                rejected_counts["no_clean_prose_sentences"] += 1
                continue

            sec_qs: list[STAIRExample] = []
            used_sents: set[str] = set()

            def _try_add(q_type: str, sent: str, variant_idx: int) -> bool:
                if len(sec_qs) >= max_questions_per_section:
                    return False
                if total_target and len(examples) + len(sec_qs) >= total_target:
                    return False

                q = self._build_natural_question(sent, q_type, variant_idx)
                if not q:
                    rejected_counts["failed_natural_phrasing"] += 1
                    return False

                s_idx = sents.index(sent)
                context = " ".join(sents[max(0, s_idx - 1) : min(len(sents), s_idx + 2)])

                if not self._is_answerable(q, sent, context, sec_title):
                    rejected_counts["failed_grounding_or_leak_check"] += 1
                    return False

                q_norm = self._normalize_q(q)
                if q_norm in seen_q_norms:
                    rejected_counts["exact_duplicate_rejected"] += 1
                    return False

                q_toks = set(q_norm.split())
                if self._is_near_duplicate(q_toks, token_sets):
                    rejected_counts["near_duplicate_rejected"] += 1
                    return False

                seen_q_norms.add(q_norm)
                token_sets.append(q_toks)
                used_sents.add(sent)

                ex = STAIRExample(
                    question_id=f"stair_q_{len(examples) + len(sec_qs) + 1:05d}",
                    question=q,
                    target_section_id=sec_id,
                    target_section_title=sec_title,
                    chapter_title=ch_title,
                    source_pages=pages,
                    question_type=q_type,
                    gold_answer=sent,
                    supporting_context=context,
                    hierarchy_path=path,
                )
                sec_qs.append(ex)
                return True

            # Pass 1: Linguistic cue matching for all 5 types
            for q_type, cue_re in [
                ("definition", self.DEF_RE),
                ("comparison", self.CMP_RE),
                ("reasoning", self.REA_RE),
                ("conceptual", self.CON_RE),
            ]:
                for v_idx, sent in enumerate(sents):
                    if sent in used_sents:
                        continue
                    if cue_re.search(sent):
                        if _try_add(q_type, sent, idx + v_idx):
                            break

            # Pass 2: Factual and remaining diverse perspectives
            type_cycle = ["factual", "conceptual", "reasoning", "comparison", "definition"]
            for s_idx, sent in enumerate(sents):
                if len(sec_qs) >= max_questions_per_section:
                    break
                if sent in used_sents:
                    continue
                for t_offset in range(len(type_cycle)):
                    q_type = type_cycle[(idx + s_idx + t_offset) % len(type_cycle)]
                    if _try_add(q_type, sent, idx + s_idx + t_offset):
                        break

            examples.extend(sec_qs)
            if total_target and len(examples) >= total_target:
                break

        for i, ex in enumerate(examples):
            ex.question_id = f"stair_q_{i + 1:05d}"

        stats = {
            "total_generated": len(examples),
            "sections_covered": len({e.target_section_id for e in examples}),
            "rejected_breakdown": dict(rejected_counts),
            "total_rejected": sum(rejected_counts.values()),
            "type_counts": dict(Counter(e.question_type for e in examples)),
        }
        logger.info(
            f"Generated {len(examples)} natural grounded examples across "
            f"{stats['sections_covered']} sections (rejected {stats['total_rejected']} candidates)."
        )
        return examples, stats

    def split_data(
        self,
        examples: list[STAIRExample],
        split_mode: str = "within_section",
        train_ratio: float = 0.70,
        val_ratio: float = 0.10,
        test_ratio: float = 0.20,
    ) -> dict[str, list[STAIRExample]]:
        """
        Partition examples into train, validation, and test splits.
        """
        if split_mode == "within_section":
            return self._split_within_section(examples, train_ratio, val_ratio, test_ratio)
        return self._split_unseen_section(examples, train_ratio, val_ratio, test_ratio)

    def _split_within_section(
        self,
        examples: list[STAIRExample],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
    ) -> dict[str, list[STAIRExample]]:
        """
        Balanced stratified split within each leaf section:
        - Every eligible leaf section has >= 1 example in train.
        - Rotates which question_type enters Pass 1 so ALL 5 question types
          are represented across train, validation, and test splits.
        """
        sec_to_exs: dict[str, list[STAIRExample]] = defaultdict(list)
        for ex in examples:
            sec_to_exs[ex.target_section_id].append(ex)

        total = len(examples)
        quotas = {
            "train": round(total * train_ratio),
            "validation": round(total * val_ratio),
            "test": total - round(total * train_ratio) - round(total * val_ratio),
        }

        # Per-type target quotas across splits so every split gets all 5 types
        type_totals = Counter(ex.question_type for ex in examples)
        type_quotas: dict[str, dict[str, int]] = {
            sp: {
                qt: round(cnt * ratio)
                for qt, cnt in type_totals.items()
            }
            for sp, ratio in [("train", train_ratio), ("validation", val_ratio), ("test", test_ratio)]
        }

        counts = {"train": 0, "validation": 0, "test": 0}
        type_counts: dict[str, Counter[str]] = {
            "train": Counter(), "validation": Counter(), "test": Counter()
        }
        splits: dict[str, list[STAIRExample]] = {"train": [], "validation": [], "test": []}

        # Pass 1: Give 1 question per section to train, rotating question index to preserve type diversity
        remaining: list[STAIRExample] = []
        for s_idx, (sid, qs) in enumerate(sec_to_exs.items()):
            pick_idx = s_idx % len(qs)
            picked = qs[pick_idx]
            picked.split = "train"
            splits["train"].append(picked)
            counts["train"] += 1
            type_counts["train"][picked.question_type] += 1

            for j, q in enumerate(qs):
                if j != pick_idx:
                    remaining.append(q)

        # Pass 2: Distribute remaining questions prioritizing per-type and global split deficits
        for q in remaining:
            qt = q.question_type

            def _score(sp: str) -> tuple[float, float]:
                type_def = type_quotas[sp].get(qt, 0) - type_counts[sp][qt]
                global_def = quotas[sp] - counts[sp]
                return (type_def, global_def)

            best_split = max(["validation", "test", "train"], key=_score)
            q.split = best_split
            splits[best_split].append(q)
            counts[best_split] += 1
            type_counts[best_split][qt] += 1

        logger.info(
            f"Balanced within-section split: train={len(splits['train'])}, "
            f"val={len(splits['validation'])}, test={len(splits['test'])}."
        )
        return splits

    def _split_unseen_section(
        self,
        examples: list[STAIRExample],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
    ) -> dict[str, list[STAIRExample]]:
        """Segregate sections completely across splits."""
        sec_to_examples: dict[str, list[STAIRExample]] = defaultdict(list)
        for ex in examples:
            sec_to_examples[ex.target_section_id].append(ex)

        total = len(examples)
        target_train = round(total * train_ratio)
        target_val = round(total * val_ratio)
        target_test = total - target_train - target_val

        splits: dict[str, list[STAIRExample]] = {"train": [], "validation": [], "test": []}

        sorted_sections = sorted(sec_to_examples.keys(), key=lambda s: (-len(sec_to_examples[s]), s))
        for sid in sorted_sections:
            exs = sec_to_examples[sid]
            if len(splits["validation"]) + len(exs) <= target_val:
                chosen = "validation"
            elif len(splits["test"]) + len(exs) <= target_test:
                chosen = "test"
            else:
                chosen = "train"

            for ex in exs:
                ex.split = chosen
                splits[chosen].append(ex)

        return splits

    def verify_quality(self, splits: dict[str, list[STAIRExample]]) -> list[str]:
        """
        Comprehensive quality control:
        1. Target section ID exists in registry.
        2. Source pages valid for section.
        3. Gold answer and supporting context verified in section's normalized text.
        4. Question is natural and answerable from supporting context.
        5. Zero duplicate questions and zero cross-split leakage.
        """
        issues: list[str] = []
        valid_sids = set(self.id_to_section.keys())

        all_exs = splits["train"] + splits["validation"] + splits["test"]
        seen_qids: set[str] = set()
        q_by_split: dict[str, set[str]] = defaultdict(set)

        for ex in all_exs:
            if ex.question_id in seen_qids:
                issues.append(f"Duplicate question_id: {ex.question_id}")
            seen_qids.add(ex.question_id)

            q_norm = self._normalize_q(ex.question)
            q_by_split[ex.split].add(q_norm)

            if ex.target_section_id not in valid_sids:
                issues.append(f"{ex.question_id}: invalid target_section_id {ex.target_section_id}")
                continue

            sec = self.id_to_section[ex.target_section_id]
            if ex.target_section_title != sec["title"]:
                issues.append(f"{ex.question_id}: title mismatch ({ex.target_section_title} != {sec['title']})")

            sec_pages = set(range(sec.get("page", 1), sec.get("end_page", sec.get("page", 1)) + 1))
            for p in ex.source_pages:
                if p not in sec_pages:
                    issues.append(f"{ex.question_id}: page {p} not in section pages {sec_pages}")

            norm_src = self.id_to_normalized.get(ex.target_section_id, sec.get("text", ""))
            if ex.gold_answer not in norm_src and ex.gold_answer not in sec.get("text", ""):
                issues.append(f"{ex.question_id}: gold_answer not found in source section text")

            if ex.gold_answer not in ex.supporting_context:
                issues.append(f"{ex.question_id}: gold_answer not in supporting_context")

            if not self._is_answerable(ex.question, ex.gold_answer, ex.supporting_context, ex.target_section_title):
                issues.append(f"{ex.question_id}: failed natural/answerability grounding check")

        # Cross-split leakage
        train_qs = q_by_split["train"]
        val_qs = q_by_split["validation"]
        test_qs = q_by_split["test"]

        if train_qs & val_qs:
            issues.append(f"Question leakage between train and validation: {len(train_qs & val_qs)} questions")
        if train_qs & test_qs:
            issues.append(f"Question leakage between train and test: {len(train_qs & test_qs)} questions")
        if val_qs & test_qs:
            issues.append(f"Question leakage between validation and test: {len(val_qs & test_qs)} questions")

        return issues

    def save_datasets(
        self,
        splits: dict[str, list[STAIRExample]],
        datasets_dir: str | Path = "data/datasets",
        eval_dir: str | Path = "data/evaluation",
    ) -> dict[str, Path]:
        """Save train, validation, and test datasets to their standard paths."""
        d_dir = Path(datasets_dir)
        e_dir = Path(eval_dir)
        d_dir.mkdir(parents=True, exist_ok=True)
        e_dir.mkdir(parents=True, exist_ok=True)

        train_path = d_dir / "stair_train.json"
        val_path = d_dir / "stair_validation.json"
        test_dataset_path = d_dir / "stair_test.json"
        test_eval_path = e_dir / "questions.json"

        train_json = json.dumps([e.to_dict() for e in splits["train"]], indent=2, ensure_ascii=False)
        val_json = json.dumps([e.to_dict() for e in splits["validation"]], indent=2, ensure_ascii=False)
        test_json = json.dumps([e.to_dict() for e in splits["test"]], indent=2, ensure_ascii=False)

        train_path.write_text(train_json, encoding="utf-8")
        val_path.write_text(val_json, encoding="utf-8")
        test_dataset_path.write_text(test_json, encoding="utf-8")
        test_eval_path.write_text(test_json, encoding="utf-8")

        return {
            "train": train_path,
            "validation": val_path,
            "test": test_eval_path,
            "stair_test": test_dataset_path,
        }
