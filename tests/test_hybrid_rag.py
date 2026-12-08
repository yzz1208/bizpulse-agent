"""Tests for Hybrid RAG engine (chunking, BM25, local dense vectors, and RRF fusion)."""

from pathlib import Path

from bizpulse.rag.hybrid import HybridKnowledgeRetriever, chunk_markdown_directory

KB_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge"


def test_markdown_chunker_preserves_sources_and_breadcrumbs() -> None:
    chunks = chunk_markdown_directory(KB_DIR)
    assert len(chunks) >= 8
    sources = {c.source for c in chunks}
    assert {"metrics_glossary.md", "return_policy_sop.md", "logistics_incident_2026q3.md"} <= sources
    assert all("#" in c.chunk_id for c in chunks)


def test_hybrid_retriever_returns_rrf_telemetry_and_accurate_hits() -> None:
    retriever = HybridKnowledgeRetriever(knowledge_dir=KB_DIR)

    gmv_hits = retriever.search("Net GMV 净成交额 取消订单 口径", top_k=3)
    assert len(gmv_hits) == 3
    assert gmv_hits[0].source == "metrics_glossary.md"
    assert gmv_hits[0].rrf_score > 0
    assert gmv_hits[0].bm25_rank is not None
    assert gmv_hits[0].vector_rank is not None

    incident_hits = retriever.search("华东分拨中心 SwiftLine 极速达 破损 时效", top_k=3)
    assert incident_hits[0].source == "logistics_incident_2026q3.md"

    sop_hits = retriever.search("damaged_in_transit 承运商切换 责任归属 工单审批", top_k=3)
    assert any(h.source == "return_policy_sop.md" for h in sop_hits)
