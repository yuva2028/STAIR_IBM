"""
tests/test_v5_hybrid_and_rag.py
──────────────────────────────
End-to-end verification for STAIR V5 fixes:
1. Zero duplicate section groups in reconstruction_audit_v4.json.
2. Balanced V5 dataset template distribution & STAIR vs. Flat RAG eval results.
3. Dense embeddings + vector index + Hybrid RRF + Grounded Answer synthesis.
4. Backend service compare endpoint (BM25 + Flat Dense RAG) & PDF upload/reset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app as fastapi_app  # noqa: E402
from app.schemas import RetrievalRequest  # noqa: E402
from app.services.stair_service import MockStairService  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from rag.chunking import TextChunker  # noqa: E402
from rag.embeddings import EmbeddingEngine  # noqa: E402
from rag.generation import RAGAnswerGenerator  # noqa: E402
from rag.indexing import FAISSChunkIndex  # noqa: E402
from src.stair.shortlist import HybridShortlister  # noqa: E402
from stair.generation.answer import GroundedAnswerGenerator  # noqa: E402
from stair.retrieval.hybrid import HybridSectionRetriever  # noqa: E402


def _make_minimal_pdf_bytes() -> bytes:
    """Construct a valid single-page PDF with selectable ASCII text using pure bytes."""
    stream_body = (
        b"BT\n"
        b"/F1 12 Tf\n"
        b"72 720 Td\n"
        b"(1 Introduction to Attention Mechanisms) Tj\n"
        b"0 -24 Td\n"
        b"(Scaled dot product attention computes compatibility weights between queries and keys.) Tj\n"
        b"ET\n"
    )
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("ascii")
            + stream_body
            + b"endstream\nendobj\n"
        ),
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objs:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(body)


def test_zero_duplicate_groups_and_v5_dataset_balance() -> None:
    audit = json.loads(
        (REPO_ROOT / "data/processed/reconstruction_audit_v4.json").read_text(encoding="utf-8")
    )
    assert audit["total_sections"] == 777
    assert audit["after_duplicate_groups"] == 0
    assert audit["after_sections_in_duplicates"] == 0
    assert audit["sections_trimmed"] == 650

    v5_stats = json.loads(
        (REPO_ROOT / "data/datasets/v5/dataset_v5_stats.json").read_text(encoding="utf-8")
    )
    assert v5_stats["train_samples"] >= 1400
    assert v5_stats["test_samples"] >= 700
    assert v5_stats["titlefree_test_samples"] >= 450
    assert abs(v5_stats["train_titlefree_pct"] - v5_stats["test_titlefree_pct"]) < 5.0

    rag_eval = json.loads((REPO_ROOT / "results/stair_vs_rag_eval.json").read_text(encoding="utf-8"))
    assert rag_eval["total_questions"] == 738
    assert rag_eval["stair_hybrid"]["page_hit_at_1_pct"] > rag_eval["flat_rag"]["page_hit_at_1_pct"]


def test_embeddings_chunk_index_and_hybrid_retrieval(tmp_path: Path) -> None:
    embedder = EmbeddingEngine(allow_download=False)
    vecs = embedder.encode(["gradient descent optimization", "convolutional layer stride"])
    assert vecs.shape == (2, 384)

    sections = [
        {
            "section_id": "sec_gd",
            "alias": "AA",
            "title": "Gradient Descent",
            "chapter_title": "Optimization Algorithms",
            "hierarchy_path": ["Optimization Algorithms", "Gradient Descent"],
            "page": 400,
            "end_page": 405,
            "reconstructed_text": (
                "Gradient descent updates model parameters iteratively opposite the gradient "
                "of the objective loss function using a learning rate eta."
            ),
        },
        {
            "section_id": "sec_cnn",
            "alias": "AB",
            "title": "Convolutions for Images",
            "chapter_title": "Convolutional Neural Networks",
            "hierarchy_path": ["Convolutional Neural Networks", "Convolutions for Images"],
            "page": 220,
            "end_page": 226,
            "reconstructed_text": (
                "Convolutional layers apply spatial cross-correlation kernels across height "
                "and width dimensions to extract translation-equivariant image features."
            ),
        },
    ]

    chunker = TextChunker(chunk_size=128, chunk_overlap=16, min_chunk_words=5)
    chunk_dicts = []
    for sec in sections:
        for idx_c, ch in enumerate(chunker.chunk_text(sec["reconstructed_text"], page_number=sec["page"])):
            chunk_dicts.append(
                {
                    "chunk_id": f"{sec['section_id']}::c{idx_c}",
                    "text": ch.text,
                    "start_page": sec["page"],
                    "end_page": sec["end_page"],
                    "section_id": sec["section_id"],
                }
            )
    idx = FAISSChunkIndex(embedder=embedder)
    idx.build(chunk_dicts)
    idx.save(tmp_path / "flat_idx")
    reloaded = FAISSChunkIndex.load(tmp_path / "flat_idx", embedder=embedder)
    hits = reloaded.search("learning rate objective loss gradient", top_k=2)
    assert len(hits) >= 1
    assert hits[0].chunk_id.startswith("sec_gd")

    retriever = HybridSectionRetriever(sections=sections, embedder=embedder)
    cands = retriever.search("How does gradient descent update weights?", top_k=2)
    assert len(cands) == 2
    assert cands[0].section_id == "sec_gd"

    gen = GroundedAnswerGenerator(use_ollama=False)
    ans = gen.generate(
        question="How does gradient descent update weights?",
        context=sections[0]["reconstructed_text"],
        section_title="Gradient Descent",
        chapter_title="Optimization Algorithms",
        page=400,
        end_page=405,
        section_id="sec_gd",
    )
    assert "Gradient descent" in ans.answer
    assert "pp. 400–405" in ans.citation
    assert ans.faithfulness_proxy > 0.5


def test_hybrid_shortlister_rank_prompt_format() -> None:
    sections = [
        {
            "section_id": "sec_bayes",
            "alias": "CI",
            "title": "Application",
            "chapter_title": "Preliminaries",
            "hierarchy_path": ["Preliminaries", "Probability", "Application"],
            "page": 100,
            "end_page": 101,
            "reconstructed_text": "Bayes theorem diagnostic test posterior probability update.",
        }
    ]
    sl = HybridShortlister(
        retriever=HybridSectionRetriever(sections=sections, embedder=EmbeddingEngine(allow_download=False)),
    )
    cands = sl.shortlist("diagnostic test posterior probability", top_k=1)
    assert len(cands) == 1
    prompt = sl.format_shortlist_prompt("diagnostic test posterior", cands, target_alias="CI")
    assert "#1 [CI] Application" in prompt
    assert "rank:#1 rrf:" in prompt


def test_backend_compare_grounded_answer_and_pdf_upload_reset() -> None:
    svc = MockStairService(mode="mock")
    ev = svc.get_evaluation()
    assert ev.stairVsRagEval is not None
    assert ev.stairVsRagEval.totalQuestions == 738

    cmp_res = svc.compare_with_bm25(
        RetrievalRequest(question="How is the derivative of a scalar function defined?")
    )
    assert cmp_res.stairResult.groundedAnswer is not None
    assert len(cmp_res.bm25Candidates) >= 1
    assert len(cmp_res.flatRagCandidates) >= 1
    assert cmp_res.flatRagTopHit is not None

    pdf_bytes = _make_minimal_pdf_bytes()
    try:
        up = svc.upload_pdf(pdf_bytes=pdf_bytes, filename="attention_demo.pdf")
        assert up.status == "ok"
        assert up.totalPages == 1
        assert up.leafSections >= 1
        assert up.dataset.sourceLabel and "attention_demo.pdf" in up.dataset.sourceLabel

        q_res = svc.retrieve(RetrievalRequest(question="What does scaled dot product attention compute?"))
        assert q_res.resolutionStatus == "resolved"
        assert q_res.groundedAnswer is not None
    finally:
        reset_res = svc.reset_corpus()
        assert reset_res.status == "ok"
        assert reset_res.dataset.totalNodes == 1037
        assert reset_res.dataset.leafSections == 777
        test_pdf = REPO_ROOT / "data/uploads/attention_demo.pdf"
        if test_pdf.exists():
            test_pdf.unlink()


def test_rag_answer_generator_and_live_fastapi_http_endpoints() -> None:
    rag_gen = RAGAnswerGenerator(use_ollama=False)
    hits = [
        type(
            "Hit",
            (),
            {
                "chunk_id": "chunk_0",
                "text": "Attention weights are computed by scaled dot product between queries and keys.",
                "start_page": 12,
                "end_page": 13,
            },
        )()
    ]
    rag_ans = rag_gen.answer_from_hits("How are attention weights computed?", hits)
    assert "Attention weights" in rag_ans.answer
    assert rag_ans.faithfulness_proxy > 0.5

    client = TestClient(fastapi_app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["mode"] == "server"
    assert r_health.json()["modelConnected"] is True

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["status"] == "ok"

    # Direct live server retrieval with zero Google Colab dependency
    r_live_srv = client.post(
        "/api/retrieve",
        json={"question": "How does scaled dot-product attention compute weights?"},
    )
    assert r_live_srv.status_code == 200
    srv_json = r_live_srv.json()
    assert srv_json["mode"] == "server"
    assert srv_json["isDemo"] is False
    assert srv_json["resolutionStatus"] == "resolved"
    assert srv_json["predictedSection"]
    assert srv_json["groundedAnswer"] is not None
    assert srv_json["groundedAnswer"]["citation"]

    r_stats = client.get("/api/project/stats")
    assert r_stats.status_code == 200
    assert len(r_stats.json()["stats"]) == 5

    r_eval = client.get("/api/evaluation")
    assert r_eval.status_code == 200
    assert r_eval.json()["stairVsRagEval"]["totalQuestions"] == 738

    r_dq = client.get("/api/data-quality")
    assert r_dq.status_code == 200
    assert r_dq.json()["v4Audit"]["after_duplicate_groups"] == 0

    r_cmp = client.post("/api/compare", json={"question": "Explain gradient descent", "mode": "mock"})
    assert r_cmp.status_code == 200
    cmp_json = r_cmp.json()
    assert cmp_json["stairResult"]["groundedAnswer"] is not None
    assert len(cmp_json["bm25Candidates"]) >= 1
    assert len(cmp_json["flatRagCandidates"]) >= 1

    pdf_bytes = _make_minimal_pdf_bytes()
    try:
        r_up = client.post(
            "/api/upload-pdf",
            files={"file": ("http_upload_test.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["leafSections"] >= 1
        assert "http_upload_test.pdf" in r_up.json()["filename"]

        r_bad = client.post(
            "/api/upload-pdf",
            files={"file": ("bad.txt", b"not a pdf file", "text/plain")},
        )
        assert r_bad.status_code == 400
    finally:
        r_rst = client.post("/api/reset-corpus")
        assert r_rst.status_code == 200
        assert r_rst.json()["dataset"]["totalNodes"] == 1037
        test_pdf = REPO_ROOT / "data/uploads/http_upload_test.pdf"
        if test_pdf.exists():
            test_pdf.unlink()
