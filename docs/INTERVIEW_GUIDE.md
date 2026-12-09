# BizPulse Agent — 简历撰写与 Agent 后端面试深度指南

本指南帮助你把 **BizPulse Agent** 真正消化成自己的工程经验，在投递 **AI Agent 应用开发 / LLM 后端开发** 岗位时，能够从架构权衡、线上坑点、安全护栏到量化评测全方位回答面试官的追问。

---

## 一、可直接写入简历的项目经历模板

> 提示：请将下方括号中的数字替换为你最近一次运行 `bizpulse eval --suite all` 在 `docs/EVAL_REPORT.md` 中实测得到的真实数据，保证**简历上的每一个数字都可现场复现**。

**BizPulse Agent — 企业级多智能体数据分析与运营决策平台**（开源项目 · Python / LangGraph / MCP v2 / FastAPI）
- **背景与架构**：针对企业商业分析中“结构化 SQL 查数 + 非结构化口径/SOP 文档检索 + 复杂归因计算 + 运营工单审批”难以自动化的痛点，设计并实现了基于 **LangGraph `StateGraph` + 标准 MCP v2 协议** 的多智能体分析决策后端（FastAPI + SSE 实时流式工作台）。
- **核心工程落地**：
  1. **原生 Loop 到多智能体编排演进**：先手写可控 Tool-Calling 循环（Reflection 自纠错、工具大结果截断、Token 预算护栏），再演进为 `Planner → RAG → SQL → Python Sandbox → Synthesizer → HITL` 多智能体状态图，实现纯口径问答与越权攻击智能路由跳过，显著降低无效探索 Token 与工具调用开销。
  2. **双层安全隔离（SQL + Python 沙箱）**：基于 `sqlglot` 实现 AST 级 SQL 安全护栏（阻断多语句/DDL/DML/PRAGMA/越权表，自动注入与钳制 `LIMIT`）配合 SQLite 只读 URI；设计 AST 静态校验 + 剥离环境密钥的子进程 Python 统计可视化沙箱，在 10 项安全评测中达到 **100% 恶意攻击拦截率与 0% 误杀**。
  3. **标准 MCP v2 解耦与 Hybrid RAG**：通过 `MCPServer`（stdio JSON-RPC）暴露 5 个工具与 2 个 Resource，利用单协程生命周期托管 `MCPToolBridge` 解决 `anyio` cancel scope 跨任务关闭问题；构建 Markdown 层次分块 + 双语 `BM25Okapi` + 向量余弦相似度 + **RRF 融合**检索，Recall@3 达 **100%**。
  4. **Checkpointer 状态持久化与 HITL 断点审批**：接入 LangGraph `SqliteSaver`，拆分 `ticket_drafter` 与 `hitl_approval` 节点，通过 `interrupt()` 与 `Command(resume=...)` 实现高危工单人工审核/改参/驳回，**断点续跑零额外 LLM 调用**；配套双层记忆（长期偏好记忆 + 长对话滚动压缩）。
  5. **可观测性与离线评测闭环**：构建 JSONL/SQLite 全链路 Trace、P50/P95 延迟与成本统计及 24 用例自动化评测管道，产出 `Native Loop` vs `LangGraph Multi-Agent` 量化对比报告。

---

## 二、Agent 后端面试高频追问与高分答法

### Q1：为什么不直接全部用单循环 ReAct，而要升级成 LangGraph 多智能体状态图？
- **答法要点**：
  - 单循环 ReAct（Phase 1 `native_loop.py`）胜在灵活，但存在三个生产痛点：**探索冗余**（每次都要 `list_tables` → 逐个 `describe_table`，多耗 2~3 轮 LLM 调用）、**上下文膨胀**（所有工具结果混在一个对话历史里，容易上下文污染）、**缺乏确定性控制流**（比如高危写操作难以保证 100% 强制人工审批）。
  - 升级为 LangGraph（Phase 2/3 `workflow.py`）后，用 **Planner 节点做意图路由**（纯口径问题跳过 SQL、越权请求直接短路拦截），用 **Specialist 隔离上下文**（SQL 专家拿到紧凑 Schema + RAG 口径，不混杂无关历史），用 **确定性图边**保证工单写入必经 `hitl_approval` 中断门禁。

### Q2：Text-to-SQL 怎么防止大模型生成删库、注入或拖垮数据库的慢查询？
- **答法要点（强调 AST 而非正则！）**：
  - 正则黑名单（如拦截 `DROP`/`DELETE` 字符串）极易被注释、大小写或 CTE 绕过，也可能误杀包含 `delete` 字段名的正常查询。
  - 我在 `sql_guard.py` 中采用 **三层纵深防御**：
    1. **AST 语法树校验（`sqlglot`）**：解析为 SQLite AST，强制单语句、根节点为 `SELECT/UNION`、遍历整棵 AST 禁止任何 DDL/DML/PRAGMA/危险函数节点，并做 **CTE 感知的表名白名单校验**（区分 CTE 临时表与物理表，拦截 `sqlite_master` 及跨库 `main.orders`）。
    2. **自动 `LIMIT` 注入与钳制**：无 `LIMIT` 自动加 `LIMIT 100`，超大 `LIMIT 10000` 自动钳制，防止百万行结果撑爆内存和 LLM 上下文。
    3. **数据库引擎级只读隔离**：连接使用 SQLite URI `mode=ro` + `PRAGMA query_only = ON`，且业务分析库（只读）与 Agent 状态库（可写）物理分离。

### Q3：LangGraph 的 `interrupt()` 断点续跑有哪些工程坑？你是怎么处理的？
- **答法要点（非常加分的实战细节）**：
  - LangGraph 在 `Command(resume=...)` 恢复执行时，会**从当前中断节点的开头重新执行**，直到 `interrupt()` 处直接返回人工提交的 resume 值。
  - 如果把“LLM 起草工单”和 `interrupt()` 写在同一个节点里，人工点完“批准”后会导致 **LLM 被重复调用一次**，既浪费 Token 又可能把草案改掉！
  - 因此我在 `workflow.py` 中将其拆分为两个独立节点：`ticket_drafter`（调一次 LLM 产出结构化草案并写入 Checkpoint）→ `hitl_approval`（纯确定性逻辑：读取 `state["ticket_draft"]` → `interrupt()` → 落库 `ops_tickets`）。单元测试 `test_hitl_checkpoint.py` 用 `CountingScriptedLLM` 严格验证了 **resume 阶段 LLM 调用次数增量 = 0**。

### Q4：你在对接推理模型和 MCP 协议时遇到过哪些真实线上/联调坑？
- **真坑 1：推理模型非流式调用 Read Timeout**：
  - 实测接入 `mimo-v2.6-flash` 时，长上下文生成最终分析报告加上推理耗时超过 60s，非流式 HTTP 请求触发 Read Timeout 并不断重试。
  - **解法**：在 `llm/client.py` 中改为 **SSE 流式增量聚合（`stream=True` + `stream_options={"include_usage": True}`）**，逐 chunk 拼接 `delta.content` 与 `delta.tool_calls`，只要服务端持续输出 token 就不会触发空闲超时。
- **真坑 2：MCP v2 stdio Client 的 `anyio` Cancel Scope 跨任务退出报错**：
  - 在同步 LangGraph 节点中复用持久化 MCP stdio 连接时，如果在协程 Task A 里进入 `stdio_client()`、在协程 Task B 里调用 `aclose()`，会触发 `RuntimeError: Attempted to exit cancel scope in a different task`。
  - **解法**：在 `mcp_server/client.py` 中用**单一后台生命周期协程 `_session_lifecycle()`** 统一 `async with stdio_client(...)` + `ClientSession(...)`，通过 `asyncio.Event` 控制关闭，确保进入和退出始终在同一个 Task 内完成。

### Q5：如何做 Context Engineering（上下文工程）和 Memory 管理？
- **答法要点**：
  - **工具层**：大结果自动按阈值截断并附带提示（`tool_output_max_chars`），引导模型改写更聚焦的聚合 SQL，防止单次查询撑爆上下文窗口。
  - **短期记忆 + 滚动压缩**：`memory/store.py` 按 `thread_id` 存储原始对话，超过窗口阈值自动将较早轮次压缩为 `rolling_summary`（Rolling Context Compaction），只保留最近 N 轮原文 + 滚动摘要。
  - **长期记忆**：独立存储跨会话用户偏好（如汇报默认 Net GMV、负责大区），支持在对话中通过“请记住…”自动捕获及 Web 端增删管理，并在每轮注入 Planner/SQL/Synthesizer 上下文。

### Q6：如何评测一个 Agent 系统，避免“玄学调优”？
- **答法要点**：
  - 区分**确定性组件评测**与**端到端轨迹评测**：
    1. **安全护栏评测**：SQL 注入 + Python 沙箱逃逸对抗集（Attack Block Rate + Benign Pass Rate）。
    2. **检索消融实验**：对比 `BM25-only` vs `Vector-only` vs `Hybrid RRF` 的 Recall@3 与 MRR。
    3. **端到端评测**：针对确定性数据库构造带标准答案的 Golden Dataset，自动校验**数值误差容忍度**、**必含口径/文档引文**、**越权拒答率**、**路由跳过率**、**平均 Token 与工具调用次数**，实现架构改动的量化 A/B 回归对比。
