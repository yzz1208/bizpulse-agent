"""Deterministic enterprise e-commerce database seed generator.

Generates a realistic 6-table SQLite database covering 2026 Q2-Q3 (Apr-Sep)
with a planted cross-table business anomaly in East China (Aug-Sep 2026)
aligned with internal knowledge base documents for Agentic SQL + RAG analysis.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

REGIONS: dict[str, list[str]] = {
    "East China": ["上海", "江苏", "浙江", "安徽"],
    "North China": ["北京", "天津", "河北", "山东"],
    "South China": ["广东", "福建", "广西"],
    "Southwest": ["四川", "重庆", "云南"],
}

PRODUCTS_CATALOG: list[tuple[str, str, str, float, float, int]] = [
    # (sku, name, category, unit_price, cost_price, is_fragile)
    ("HA-101", "智能变频空气炸锅 Pro", "Home Appliances", 599.0, 310.0, 1),
    ("HA-102", "静音破壁料理机 X5", "Home Appliances", 899.0, 480.0, 1),
    ("HA-103", "全自动意式咖啡机 Mini", "Home Appliances", 1499.0, 820.0, 1),
    ("HA-104", "高速负离子吹风机", "Home Appliances", 429.0, 200.0, 1),
    ("HA-105", "恒温养生陶瓷炖锅", "Home Appliances", 369.0, 175.0, 1),
    ("HA-106", "桌面空气净化器 S2", "Home Appliances", 699.0, 360.0, 1),
    ("BT-201", "玻尿酸修护精华液 50ml", "Beauty", 329.0, 110.0, 1),
    ("BT-202", "紧致抗老面霜 60g", "Beauty", 459.0, 165.0, 1),
    ("BT-203", "氨基酸温和洁面乳", "Beauty", 149.0, 45.0, 0),
    ("BT-204", "玫瑰精油香薰礼盒", "Beauty", 289.0, 95.0, 1),
    ("BT-205", "清透倍护防晒乳", "Beauty", 199.0, 62.0, 0),
    ("BT-206", "焕亮修护眼霜 20ml", "Beauty", 379.0, 130.0, 1),
    ("EL-301", "主动降噪蓝牙耳机 Air", "Electronics", 799.0, 420.0, 1),
    ("EL-302", "氮化镓 100W 快充头", "Electronics", 189.0, 85.0, 0),
    ("EL-303", "机械键盘 87键三模", "Electronics", 499.0, 240.0, 0),
    ("EL-304", "磁吸无线充电宝 10000mAh", "Electronics", 229.0, 105.0, 0),
    ("EL-305", "4K 便携显示器 15.6寸", "Electronics", 1299.0, 740.0, 1),
    ("EL-306", "智能运动手环 Pro", "Electronics", 349.0, 165.0, 0),
    ("AP-401", "新疆长绒棉基础T恤", "Apparel", 129.0, 45.0, 0),
    ("AP-402", "轻薄防晒皮肤衣", "Apparel", 249.0, 95.0, 0),
    ("AP-403", "商务免烫修身衬衫", "Apparel", 299.0, 115.0, 0),
    ("AP-404", "高弹力运动休闲裤", "Apparel", 269.0, 105.0, 0),
    ("AP-405", "针织开衫外套", "Apparel", 389.0, 155.0, 0),
    ("AP-406", "透气网面慢跑鞋", "Apparel", 459.0, 195.0, 0),
]

SCHEMA_SQL = """
DROP TABLE IF EXISTS logistics_events;
DROP TABLE IF EXISTS returns;
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS users;

CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    region TEXT NOT NULL,
    province TEXT NOT NULL,
    vip_tier TEXT NOT NULL CHECK (vip_tier IN ('standard', 'silver', 'gold')),
    registered_at TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT UNIQUE NOT NULL,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL,
    cost_price REAL NOT NULL,
    is_fragile INTEGER NOT NULL CHECK (is_fragile IN (0, 1))
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    region TEXT NOT NULL,
    order_date TEXT NOT NULL,
    order_month TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('completed', 'returned', 'cancelled')),
    total_amount REAL NOT NULL,
    carrier TEXT NOT NULL,
    shipping_cost REAL NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    subtotal REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE returns (
    return_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    return_date TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    refund_amount REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('approved', 'rejected', 'pending')),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

CREATE TABLE logistics_events (
    event_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL,
    carrier TEXT NOT NULL,
    region TEXT NOT NULL,
    delivery_hours REAL NOT NULL,
    damaged INTEGER NOT NULL CHECK (damaged IN (0, 1)),
    sla_breached INTEGER NOT NULL CHECK (sla_breached IN (0, 1)),
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);

CREATE INDEX idx_orders_month_region ON orders(order_month, region);
CREATE INDEX idx_orders_user ON orders(user_id);
CREATE INDEX idx_order_items_order ON order_items(order_id);
CREATE INDEX idx_returns_order ON returns(order_id);
CREATE INDEX idx_logistics_order ON logistics_events(order_id);
"""


def _random_day_in_month(rng: random.Random, year: int, month: int) -> date:
    if month == 12:
        next_month = date(year + 1, 1, 1)
    else:
        next_month = date(year, month + 1, 1)
    days_in_month = (next_month - date(year, month, 1)).days
    return date(year, month, rng.randint(1, days_in_month))


def seed_database(db_path: Path, seed: int = 42, force: bool = False) -> dict[str, int]:
    """Create and populate the deterministic BizPulse SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists() and not force:
        with sqlite3.connect(db_path) as conn:
            counts = {}
            for table in (
                "users",
                "products",
                "orders",
                "order_items",
                "returns",
                "logistics_events",
            ):
                counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            return counts

    rng = random.Random(seed)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)

        # 1. Seed products
        product_rows = []
        for idx, (sku, name, cat, price, cost, fragile) in enumerate(PRODUCTS_CATALOG, start=1):
            product_rows.append((idx, sku, name, cat, price, cost, fragile))
        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)",
            product_rows,
        )
        products_by_cat: dict[str, list[tuple[int, str, str, str, float, float, int]]] = {}
        for p in product_rows:
            products_by_cat.setdefault(p[3], []).append(p)

        # 2. Seed users (600 users distributed across 4 regions, weighted toward East China)
        region_weights = [
            ("East China", 210),
            ("North China", 150),
            ("South China", 140),
            ("Southwest", 100),
        ]
        users_by_region: dict[str, list[int]] = {r: [] for r in REGIONS}
        user_rows = []
        uid = 1
        for region, count in region_weights:
            provinces = REGIONS[region]
            for _ in range(count):
                prov = rng.choice(provinces)
                tier = rng.choices(["standard", "silver", "gold"], weights=[0.55, 0.30, 0.15])[0]
                reg_date = date(2025, 1, 1) + timedelta(days=rng.randint(0, 420))
                user_rows.append((uid, f"user_{uid:04d}", region, prov, tier, reg_date.isoformat()))
                users_by_region[region].append(uid)
                uid += 1
        conn.executemany("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", user_rows)

        # 3. Seed orders across 2026-04 to 2026-09 (6 months)
        months = [(2026, m) for m in range(4, 10)]
        monthly_order_targets = {
            "East China": 165,
            "North China": 115,
            "South China": 110,
            "Southwest": 80,
        }

        order_rows = []
        item_rows = []
        return_rows = []
        logistics_rows = []

        order_id = 1
        item_id = 1
        return_id = 1
        event_id = 1

        # Track churned East China users hurt by SwiftLine in Aug so Sep repeat rate drops realistically
        hurt_east_users: set[int] = set()

        for year, month in months:
            order_month = f"{year}-{month:02d}"
            is_q3_incident = month in (8, 9)

            for region, base_orders in monthly_order_targets.items():
                pool = users_by_region[region]
                # Create a core repeat-buyer cohort (first 45% of users buy more frequently)
                loyal_pool = pool[: int(len(pool) * 0.45)]
                casual_pool = pool[int(len(pool) * 0.45) :]

                target_n = base_orders
                if region == "East China" and month == 9:
                    # Slight order volume dip in Sep due to customer churn from Aug incidents
                    target_n = int(base_orders * 0.88)

                for _ in range(target_n):
                    # Choose buyer: normally 62% from loyal cohort (healthy repeat rate)
                    loyal_prob = 0.62
                    if region == "East China" and month == 9:
                        loyal_prob = 0.38  # Visible repeat-rate drop after Aug logistics incident

                    if rng.random() < loyal_prob:
                        # Avoid hurt users repeating in Sep
                        candidates = [u for u in loyal_pool if u not in hurt_east_users]
                        user_id = rng.choice(candidates or casual_pool)
                    else:
                        user_id = rng.choice(casual_pool)

                    o_date = _random_day_in_month(rng, year, month)

                    # Pick primary category
                    category = rng.choices(
                        ["Home Appliances", "Beauty", "Electronics", "Apparel"],
                        weights=[0.32, 0.28, 0.20, 0.20],
                    )[0]
                    primary_prod = rng.choice(products_by_cat[category])

                    # Build 1-2 line items
                    chosen_items = [(primary_prod, rng.choices([1, 2], weights=[0.8, 0.2])[0])]
                    if rng.random() < 0.28:
                        second_cat = rng.choice(list(products_by_cat.keys()))
                        second_prod = rng.choice(products_by_cat[second_cat])
                        if second_prod[0] != primary_prod[0]:
                            chosen_items.append((second_prod, 1))

                    total_amount = round(sum(p[4] * qty for p, qty in chosen_items), 2)
                    has_fragile = any(p[6] == 1 for p, _ in chosen_items)

                    # Carrier routing logic
                    is_east_incident = region == "East China" and is_q3_incident
                    swiftline_prob = (
                        0.62
                        if is_east_incident and category in ("Home Appliances", "Beauty")
                        else (0.15 if is_east_incident else 0.0)
                    )
                    if swiftline_prob > 0.0 and rng.random() < swiftline_prob:
                        carrier = "SwiftLine"
                    else:
                        carrier = rng.choices(["FastTrack", "CloudWing"], weights=[0.60, 0.40])[0]

                    shipping_cost_map = {
                        "FastTrack": round(rng.uniform(11.5, 13.0), 2),
                        "CloudWing": round(rng.uniform(10.5, 12.0), 2),
                        "SwiftLine": round(rng.uniform(8.8, 10.0), 2),
                    }
                    shipping_cost = shipping_cost_map[carrier]

                    # ~4% cancelled orders across all regions/months (tests Net GMV exclusion rule)
                    if rng.random() < 0.04:
                        order_rows.append(
                            (
                                order_id,
                                user_id,
                                region,
                                o_date.isoformat(),
                                order_month,
                                "cancelled",
                                total_amount,
                                carrier,
                                0.0,
                            )
                        )
                        for p, qty in chosen_items:
                            item_rows.append(
                                (item_id, order_id, p[0], qty, p[4], round(p[4] * qty, 2))
                            )
                            item_id += 1
                        order_id += 1
                        continue

                    # Logistics performance simulation
                    if carrier == "SwiftLine" and region == "East China" and is_q3_incident:
                        delivery_hours = round(max(24.0, rng.gauss(59.0, 14.0)), 1)
                        damage_prob = 0.28 if has_fragile else 0.09
                        damaged = 1 if rng.random() < damage_prob else 0
                    elif carrier == "FastTrack":
                        delivery_hours = round(max(14.0, rng.gauss(26.5, 5.5)), 1)
                        damaged = 1 if rng.random() < (0.012 if has_fragile else 0.005) else 0
                    else:  # CloudWing
                        delivery_hours = round(max(16.0, rng.gauss(30.5, 6.5)), 1)
                        damaged = 1 if rng.random() < (0.018 if has_fragile else 0.008) else 0

                    sla_breached = 1 if delivery_hours > 48.0 else 0

                    # Determine return outcome
                    returned = False
                    reason_code = ""
                    if damaged == 1 and rng.random() < 0.90:
                        returned = True
                        reason_code = "damaged_in_transit"
                    elif sla_breached == 1 and rng.random() < 0.22:
                        returned = True
                        reason_code = "late_delivery"
                    elif rng.random() < 0.036:
                        returned = True
                        reason_code = rng.choices(
                            ["customer_changed_mind", "quality_defect", "not_as_described"],
                            weights=[0.55, 0.25, 0.20],
                        )[0]

                    status = "returned" if returned else "completed"

                    if returned and region == "East China" and month == 8 and carrier == "SwiftLine":
                        hurt_east_users.add(user_id)

                    order_rows.append(
                        (
                            order_id,
                            user_id,
                            region,
                            o_date.isoformat(),
                            order_month,
                            status,
                            total_amount,
                            carrier,
                            shipping_cost,
                        )
                    )
                    for p, qty in chosen_items:
                        item_rows.append((item_id, order_id, p[0], qty, p[4], round(p[4] * qty, 2)))
                        item_id += 1

                    logistics_rows.append(
                        (
                            event_id,
                            order_id,
                            carrier,
                            region,
                            delivery_hours,
                            damaged,
                            sla_breached,
                        )
                    )
                    event_id += 1

                    if returned:
                        ret_date = o_date + timedelta(days=rng.randint(2, 7))
                        ret_status = (
                            "approved"
                            if reason_code in ("damaged_in_transit", "late_delivery", "quality_defect")
                            else rng.choices(["approved", "rejected"], weights=[0.88, 0.12])[0]
                        )
                        refund_amt = total_amount if ret_status == "approved" else 0.0
                        return_rows.append(
                            (
                                return_id,
                                order_id,
                                ret_date.isoformat(),
                                reason_code,
                                refund_amt,
                                ret_status,
                            )
                        )
                        return_id += 1

                    order_id += 1

        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", order_rows)
        conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", item_rows)
        conn.executemany("INSERT INTO returns VALUES (?, ?, ?, ?, ?, ?)", return_rows)
        conn.executemany(
            "INSERT INTO logistics_events VALUES (?, ?, ?, ?, ?, ?, ?)",
            logistics_rows,
        )
        conn.commit()

        return {
            "users": len(user_rows),
            "products": len(product_rows),
            "orders": len(order_rows),
            "order_items": len(item_rows),
            "returns": len(return_rows),
            "logistics_events": len(logistics_rows),
        }
    finally:
        conn.close()


if __name__ == "__main__":
    from bizpulse.config import get_settings

    settings = get_settings()
    target = settings.resolve_path(settings.db_path)
    counts = seed_database(target, force=True)
    print(f"Seeded database at {target}: {counts}")
