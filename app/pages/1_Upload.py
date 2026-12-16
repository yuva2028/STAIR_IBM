"""
app/pages/1_Upload.py
─────────────────────
Streamlit page — PDF upload and initial extraction.

This page will:
1. Accept a PDF file upload.
2. Save it to data/raw/.
3. Run PDFExtractor to get page text and ToC.
4. Display the extracted ToC as a visual tree.
5. Store results in Streamlit session state for use by other pages.
"""

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import streamlit as st

st.set_page_config(page_title="Upload PDF — STAIR", page_icon="📄", layout="wide")

st.title("📄 Upload Textbook PDF")
st.markdown(
    "Upload an academic textbook PDF. STAIR will extract its Table of Contents "
    "and prepare it for both retrieval pipelines."
)

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help="Textbook or academic document with a Table of Contents.",
)

if uploaded_file is not None:
    # ── Save to data/raw/ ────────────────────────────────────────────────
    raw_dir = _root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    save_path = raw_dir / uploaded_file.name

    with open(save_path, "wb") as fh:
        fh.write(uploaded_file.read())

    st.success(f"✅ Saved: **{uploaded_file.name}** ({save_path.stat().st_size // 1024} KB)")
    st.session_state["pdf_path"] = str(save_path)
    st.session_state["pdf_name"] = uploaded_file.name

    # ── Extract ──────────────────────────────────────────────────────────
    with st.spinner("Extracting text and Table of Contents…"):
        try:
            from stair.pdf.extractor import PDFExtractor

            with PDFExtractor(save_path) as ex:
                pages = ex.extract_pages()
                toc = ex.extract_toc()
                toc_dicts = ex.toc_as_dicts()

            st.session_state["pages"] = pages
            st.session_state["toc"] = toc
            st.session_state["toc_dicts"] = toc_dicts

            # ── Display summary ───────────────────────────────────────────
            col1, col2, col3 = st.columns(3)
            col1.metric("Pages", len(pages))
            col2.metric("ToC Entries", sum(1 for _ in _flatten_toc(toc)))
            col3.metric("Avg Words / Page",
                        int(sum(len(p.text.split()) for p in pages) / max(len(pages), 1)))

            st.markdown("### 📑 Extracted Table of Contents")
            if toc:
                _render_toc_tree(toc)
            else:
                st.warning(
                    "No Table of Contents found. "
                    "STAIR will use heuristic heading detection."
                )

        except ImportError as e:
            st.error(f"Missing dependency: {e}\n\nRun: `pip install -r requirements.txt`")
        except Exception as e:
            st.error(f"Extraction failed: {e}")
else:
    st.info("👆 Upload a PDF to get started.")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _flatten_toc(entries, _result=None):
    if _result is None:
        _result = []
    for e in entries:
        _result.append(e)
        _flatten_toc(e.children, _result)
    return _result


def _render_toc_tree(entries, indent=0):
    for entry in entries:
        prefix = "  " * indent + ("▸ " if entry.children else "• ")
        st.markdown(
            f"{prefix}**{entry.title}** "
            f"<span style='color:grey;font-size:0.8em'>p.{entry.page_number}</span>",
            unsafe_allow_html=True,
        )
        if entry.children:
            _render_toc_tree(entry.children, indent + 1)
