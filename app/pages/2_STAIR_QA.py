"""
app/pages/2_STAIR_QA.py
────────────────────────
Streamlit page — STAIR structure-aware Q&A.

Placeholder for Milestone 3+ (Hierarchical retriever + LLM generation).
"""

import streamlit as st

st.set_page_config(page_title="STAIR Q&A", page_icon="🔵", layout="wide")
st.title("🔵 STAIR Q&A — Structure-Aware Retrieval")

if "pdf_name" not in st.session_state:
    st.warning("Please upload a PDF first on the **📄 Upload** page.")
else:
    st.info(
        f"**Document loaded:** {st.session_state['pdf_name']}\n\n"
        "🔲 STAIR retriever will be enabled in **Milestone 3**."
    )
    st.text_input("Ask a question about your textbook:", disabled=True,
                  placeholder="Coming soon…")
