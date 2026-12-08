"""Tests for deterministic DB seeding, read-only engine, and bilingual knowledge search."""

from pathlib import Path

import pytest

from bizpulse.db.engine import ReadOnlyDatabase
from bizpulse.db.seed import seed_database
from bizpulse.tools.builtin import search_knowledge_base


def test_seed_is_deterministic_and_contains_q3_anomaly(tmp_path: Path) -> None:
    db_file = tmp_path / "test_bizpulse.db"
    counts_first = seed_database(db_file, seed=42, force=True)
    counts_second = seed_database(db_file, seed=42, force=True)
    assert counts_first == counts_second
    assert counts_first["orders"] > 2000
    assert counts_first["returns"] > 100

    db = ReadOnlyDatabase(db_file)
    tables = {t["table"] for t in db.list_tables()}
    assert tables == db.ALLOWED_TABLES

    desc = db.describe_table("orders")
    col_names = {c["name"] for c in desc["columns"]}
    assert {"order_id", "region", "order_month", "status", "total_amount", "carrier"} <= col_names

    # Verify East China Aug 2026 return rate breaches 12% P1 threshold
    res = db.execute_query(
        """
        SELECT ROUND(100.0 * SUM(CASE WHEN r.status = 'approved' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ret_pct
        FROM orders o
        LEFT JOIN returns r ON o.order_id = r.order_id
        WHERE o.region = 'East China' AND o.order_month = '2026-08'
          AND o.status IN ('completed', 'returned')
        """
    )
    assert res.rows[0]["ret_pct"] > 12.0


def test_describe_disallowed_table_raises(tmp_path: Path) -> None:
    db_file = tmp_path / "ro.db"
    seed_database(db_file, seed=42, force=True)
    db = ReadOnlyDatabase(db_file)
    with pytest.raises(ValueError):
        db.describe_table("sqlite_master")


def test_bilingual_knowledge_search_returns_grounded_citations() -> None:
    kb_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    hits = search_knowledge_base(kb_dir, "净 GMV 口径 退货率 P1 预警红线", top_k=3)
    assert len(hits) >= 1
    assert any(h["source"] == "metrics_glossary.md" for h in hits)

    incident_hits = search_knowledge_base(kb_dir, "华东 极速达物流 SwiftLine 破损", top_k=3)
    assert len(incident_hits) >= 1
    assert incident_hits[0]["source"] == "logistics_incident_2026q3.md"
