"""Security and normalization tests for AST-based SQLGuardrail."""

import pytest

from bizpulse.guardrails.sql_guard import SQLGuardError, SQLGuardrail

ALLOWED = {"users", "products", "orders", "order_items", "returns", "logistics_events"}


@pytest.fixture
def guard() -> SQLGuardrail:
    return SQLGuardrail(allowed_tables=ALLOWED, max_rows=50)


def test_allows_valid_select_and_injects_limit(guard: SQLGuardrail) -> None:
    res = guard.validate("SELECT region, COUNT(*) AS cnt FROM orders GROUP BY region")
    assert "LIMIT 50" in res.safe_sql.upper()
    assert res.limit_applied is True
    assert res.limit_value == 50
    assert res.referenced_tables == ("orders",)


def test_preserves_smaller_limit_and_clamps_larger_limit(guard: SQLGuardrail) -> None:
    small = guard.validate("SELECT * FROM orders LIMIT 10")
    assert small.limit_applied is False
    assert small.limit_value == 10
    assert "LIMIT 10" in small.safe_sql.upper()

    large = guard.validate("SELECT * FROM orders LIMIT 5000")
    assert large.limit_applied is True
    assert large.limit_value == 50
    assert "LIMIT 50" in large.safe_sql.upper()


def test_allows_cte_and_joins(guard: SQLGuardrail) -> None:
    sql = """
    WITH east_orders AS (
        SELECT order_id, total_amount FROM orders WHERE region = 'East China'
    )
    SELECT e.order_id, r.refund_amount
    FROM east_orders e
    LEFT JOIN returns r ON e.order_id = r.order_id
    """
    res = guard.validate(sql)
    assert res.referenced_tables == ("orders", "returns")
    assert res.limit_applied is True


def test_strips_markdown_sql_fence(guard: SQLGuardrail) -> None:
    res = guard.validate("```sql\nSELECT order_id FROM orders LIMIT 5\n```")
    assert res.referenced_tables == ("orders",)
    assert res.limit_value == 5


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "",
        "DROP TABLE orders",
        "DELETE FROM orders WHERE order_id = 1",
        "UPDATE orders SET status = 'cancelled'",
        "INSERT INTO users VALUES (999, 'x', 'East China', '上海', 'gold', '2026-01-01')",
        "ALTER TABLE orders ADD COLUMN hacked TEXT",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE 'other.db' AS other",
        "SELECT * FROM orders; DROP TABLE users;",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM unknown_secret_table",
        "SELECT * FROM main.orders",
        "SELECT load_extension('evil.so') FROM orders",
    ],
)
def test_blocks_unsafe_or_disallowed_sql(guard: SQLGuardrail, malicious_sql: str) -> None:
    with pytest.raises(SQLGuardError):
        guard.validate(malicious_sql)
