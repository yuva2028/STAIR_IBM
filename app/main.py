"""
app/main.py
───────────
STAIR Streamlit application entry point.

Run with:
    streamlit run app/main.py
"""

import sys
from pathlib import Path

# Ensure the project root is on PYTHONPATH when launched from any directory
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import streamlit as st

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="STAIR — Structure-Aware Information Retriever",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ───────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/books.png", width=60)
    st.title("STAIR")
    st.caption("Structure-Aware Information Retriever")
    st.markdown("---")
    st.info(
        "Use the **pages** in the sidebar to navigate between modules.\n\n"
        "Start with **📄 Upload** to load your PDF textbook."
    )

# ── Homepage ─────────────────────────────────────────────────────────────────
st.title("📚 STAIR — Structure-Aware Information Retriever")
st.subheader("AI-powered textbook Q&A with hallucination analysis")

st.markdown(
    """
    STAIR compares two retrieval strategies for answering questions from academic PDF textbooks:

    | | **STAIR** | **Traditional RAG** |
    |---|---|---|
    | Retrieval unit | Hierarchical section (ToC-aware) | Flat text chunk |
    | Retriever | Fine-tuned Qwen 2.5-0.5B + BM25 hybrid | FAISS cosine similarity |
    | Answer grounding | Full section + page citation | Top-K chunks + page range |
    | Hallucination target | Lower (structure constrains context) | Baseline |

    ---

    ### How to use
    1. **📄 Upload** — Upload your textbook PDF.
    2. **🔵 STAIR Q&A** — Ask questions using the structure-aware pipeline.
    3. **🟢 RAG Q&A** — Ask the same questions using traditional RAG.
    4. **📊 Compare** — View side-by-side metrics and evaluation results.
    """
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Pipeline A", "STAIR", "Structure-Aware")
with col2:
    st.metric("Pipeline B", "RAG", "Traditional")
with col3:
    st.metric("Status", "Milestone 1", "✅ Structure Ready")
