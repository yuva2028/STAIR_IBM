"""
app/pages/4_Compare.py
──────────────────────
Streamlit page — Side-by-side comparison of STAIR vs. RAG metrics.

Placeholder for Milestone 8 (RAGAS evaluation results).
"""

import streamlit as st

st.set_page_config(page_title="Compare — STAIR", page_icon="📊", layout="wide")
st.title("📊 STAIR vs. RAG — Comparison Dashboard")
st.info("🔲 Evaluation results will appear here in **Milestone 8** after running RAGAS.")

st.markdown("""
### Metrics that will be compared

| Metric | Description |
|--------|-------------|
| Faithfulness | Is the answer supported by retrieved context? |
| Answer Relevancy | Does the answer address the question? |
| Context Precision | Are retrieved sections relevant? |
| Context Recall | Is sufficient context retrieved? |
| Hallucination Rate | Fraction of unsupported claims |
| Recall@1 / @3 | Retrieval hit rate at top-1 and top-3 |
| Citation Accuracy | Do page citations match source text? |
| Response Time | End-to-end latency (seconds) |
""")
