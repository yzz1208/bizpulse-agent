# 企业核心经营指标口径手册 (Metrics Glossary v2.3)

最后更新：2026-07-01 | 负责部门：商业分析部（BI & Data Governance）

## 1. 收入与订单指标

### 1.1 成交总额（Gross GMV）
- **定义**：统计周期内所有非取消订单（`orders.status IN ('completed', 'returned')`）的 `total_amount` 之和。
- **注意**：严禁将 `status = 'cancelled'` 的订单计入 GMV。

### 1.2 净成交额（Net GMV）
- **定义**：`Gross GMV - 已批准退款金额`（即 `returns.status = 'approved'` 的 `refund_amount` 之和）。
- **业务规则**：所有向管理层汇报的月度/季度营收分析，默认以 **Net GMV** 为准，除非明确要求看 Gross GMV。

### 1.3 退货率（Return Rate）
- **定义**：统计周期内发生已批准退货（`returns.status = 'approved'`）的订单数 / 同期有效成交订单数（`orders.status IN ('completed', 'returned')`）。
- **预警红线**：
  - 正常区间：`< 6.0%`
  - **P2 二级预警**：`8.0% <= 退货率 < 12.0%`（需区域运营 48 小时内复盘）
  - **P1 一级预警**：`退货率 >= 12.0%`（必须触发跨部门应急工单，并暂停问题承运商或 SKU 派单）

## 2. 用户留存与复购指标

### 2.1 月度复购率（Monthly Repeat Purchase Rate）
- **定义**：统计月份内，有 2 笔及以上有效订单（`orders.status IN ('completed', 'returned')`）或此前已有历史订单并在本月再次下单的独立用户数 / 本月有有效订单的独立用户总数。
- **简化查询口径（周期内复购）**：若分析季度或某时间段内的复购用户占比，可计算该时间段内 `COUNT(order_id) >= 2` 的用户数 / 该时间段内下单总用户数，并在报告中注明口径。

## 3. 区域编码对照（Region Mapping）

| 数据库 `region` 字段 | 中文大区 | 覆盖省市 |
| --- | --- | --- |
| `East China` | 华东 | 上海、江苏、浙江、安徽 |
| `North China` | 华北 | 北京、天津、河北、山东 |
| `South China` | 华南 | 广东、福建、广西 |
| `Southwest` | 西南 | 四川、重庆、云南 |

## 4. 物流 SLA 标准

- **标准签收时效**：同城 `<= 24h`，跨省干线 `<= 36h`。
- **超时定义**：`delivery_hours > 48` 视为严重履约超时（`sla_breached = 1`）。
- **破损红线**：单承运商月度运输破损率（`damaged = 1` 占比）不得高于 `2.0%`。
