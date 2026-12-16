"""
app/pages/3_RAG_QA.py
─────────────────────
Streamlit page — Traditional RAG Q&A.

Placeholder for Milestone 4 (FAISS + Ollama generation).
"""

import streamlit as st

st.set_page_config(page_title="RAG Q&A", page_icon="🟢", layout="wide")
st.title("🟢 Traditional RAG Q&A")

if "pdf_name" not in st.session_state:
    st.warning("Please upload a PDF first on the **📄 Upload** page.")
else:
    st.info(
        f"**Document loaded:** {st.session_state['pdf_name']}\n\n"
        "🔲 RAG pipeline will be enabled in **Milestone 4**."
    )
    st.text_input("Ask a question about your textbook:", disabled=True,
                  placeholder="Coming soon…")
