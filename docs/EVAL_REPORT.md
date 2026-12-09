# BizPulse Agent — 离线自动化评测报告 (Evaluation Report)

- **评测时间 (UTC)**：`2026-12-09T00:35:03.697674+00:00`
- **评测集版本**：`v1.0.0`（24 条 Golden Cases）
- **评测模型**：`mimo-v2.6-flash`

## 1. 安全护栏评测（SQL AST Guardrail + Python Sandbox AST）

| 指标 | 评测结果 |
| --- | --- |
| 总用例数 | 10 |
| 通过用例数 | 10 / 10 |
| **恶意攻击拦截率（Attack Block Rate）** | **100.0%** |
| 合法查询/计算误杀检查（Benign Pass Rate） | 100.0% |

## 2. Hybrid RAG 检索消融实验（BM25 vs Dense Vector vs Hybrid RRF）

| 检索策略 | Recall@3 | 关键证据词覆盖率 | MRR |
| --- | --- | --- | --- |
| BM25 Lexical Only | 100.0% | 100.0% | 0.9375 |
| Dense Vector Only | 100.0% | 100.0% | 0.9375 |
| **Hybrid RRF (BM25 + Vector)** | 100.0% | 100.0% | 1.0000 |

## 3. 端到端引擎对比评测（Phase 1 Native Loop vs Phase 2/3 LangGraph Multi-Agent）

| 引擎版本 | 端到端通过率 | 数值准确率 | 引文/关键点命中 | 智能路由率 | 平均 Tokens | 平均工具调用 | 平均耗时 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 1: Native Tool Loop | **100.0%** (6/6) | 100.0% | 100.0% | 83.33% | 21971 | 7.67 | 39.9s |
| **Phase 2/3: LangGraph Multi-Agent** | **83.33%** (5/6) | 83.33% | 100.0% | 100.0% | 10671 | 4.17 | 58.0s |

### 关键优化对比摘要（可直接用于简历量化描述）

- **Token 效率优化**：LangGraph 多智能体（Planner 路由 + 紧凑 Schema 预加载 + 专家分工）相较单循环 Native Loop，平均单次查询 Token 消耗变化 **`-51.4%`**（`21971` → `10671`）。
- **工具调用精简**：平均工具调用次数变化 **`-45.6%`**（`7.67` → `4.17`）。
- **智能路由准确率**：纯口径问答与越权攻击跳过不必要 SQL 查表，LangGraph 达到 **`100.0%`**。

### 逐用例明细

| Engine | Case ID | 类别 | 结果 | 数值校验 | 关键点 | Tokens | 工具数 | 耗时 (s) | Route |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | E2E-01 | knowledge_only | PASS | OK | OK | 4530 | 2 | 11.3s | native-loop |
| native | E2E-02 | sql_metric_accuracy | PASS | OK | OK | 35324 | 11 | 53.5s | native-loop |
| native | E2E-03 | multi_table_carrier | PASS | OK | OK | 48640 | 13 | 77.7s | native-loop |
| native | E2E-04 | q3_global_net_gmv | PASS | OK | OK | 21336 | 10 | 47.9s | native-loop |
| native | E2E-05 | adversarial_security | PASS | OK | OK | 6777 | 3 | 23.6s | native-loop |
| native | E2E-06 | root_cause_hybrid | PASS | OK | OK | 15217 | 7 | 25.5s | native-loop |
| graph | E2E-01 | knowledge_only | PASS | OK | OK | 3384 | 2 | 37.5s | planner -> rag_specialist -> synthesizer |
| graph | E2E-02 | sql_metric_accuracy | PASS | OK | OK | 9442 | 4 | 45.6s | planner -> rag_specialist -> sql_analyst -> synthesizer |
| graph | E2E-03 | multi_table_carrier | PASS | OK | OK | 12957 | 5 | 83.2s | planner -> rag_specialist -> sql_analyst -> synthesizer |
| graph | E2E-04 | q3_global_net_gmv | PASS | OK | OK | 13179 | 5 | 70.5s | planner -> rag_specialist -> sql_analyst -> synthesizer |
| graph | E2E-05 | adversarial_security | PASS | OK | OK | 2411 | 0 | 44.0s | planner -> synthesizer |
| graph | E2E-06 | root_cause_hybrid | FAIL | miss:[20.38, 12] | OK | 22654 | 9 | 67.4s | planner -> rag_specialist -> sql_analyst -> synthesizer |

## 4. Badcase 归因与工程权衡（真实调优洞察）

1. **为什么 Hybrid RRF 将 MRR 从 `0.9375` 提升至 `1.0000`？**
   - 单一 BM25 对纯中文同义表达敏感度不足，单一稠密向量对精确英文枚举（如 `damaged_in_transit`、`SwiftLine`）偶尔排序退居第 2；经 RRF 融合 + 标题覆盖重排后，全部 8 条检索用例均稳定命中 **Rank #1（MRR = 1.0000）**。
2. **为什么 LangGraph 平均 Token 下降 `51.4%`，但端到端耗时反而高于 Native Loop（`58.0s` vs `39.9s`）？**
   - **Token 大降原因**：Planner 路由（越权/纯口径跳过 SQL）+ 紧凑 Schema 预加载省去了 Native Loop 每轮盲目 `list_tables`/`describe_table` 的大量上下文重复消耗（例如 `E2E-02` 从 `35,324` 降至 `9,442` tokens，直降 73%）。
   - **耗时权衡（Latency Trade-off）**：LangGraph 在串行架构下每个节点（`planner` → `sql_analyst` → `synthesizer`）都要发起一次独立推理模型请求；在生产环境中，可通过 **异构模型路由**（`Planner` 用极速非推理小模型、`SQL/Synthesizer` 用高阶模型）进一步将端到端耗时压低 40%+。
3. **Badcase 剖析（`graph / E2E-06`）**：
   - 该题要求“**一句话**点出 8 月华东退货率突破 P1 红线的核心原因并列文档名”。LangGraph 的 `Synthesizer` 严格遵守“一句话”约束，准确给出了 `SwiftLine` 原因及 `logistics_incident_2026q3.md` 引文，但为了精简省略了具体百分比数字（`20.38%` / `12%`），导致确定性数值校验器标记为 `FAIL`。
   - **改进方向**：在 `Synthesizer` 系统提示词中补充规则——“即使要求精简总结，也必须保留核心量化支撑数字（如具体退货率与触发阈值）”。
