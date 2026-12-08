# BizPulse Agent — 企业级多智能体数据分析与运营决策平台

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-blueviolet.svg)](https://docs.astral.sh/uv/)
[![SQL Guardrails](https://img.shields.io/badge/security-sqlglot%20AST-green.svg)](https://github.com/tobymao/sqlglot)

**BizPulse Agent** 是一个面向生产级后端工程实践的 AI Agent 项目，解决企业真实商业分析与运营决策场景：结合 **结构化 SQL 查数（Text-to-SQL）**、**非结构化企业知识库检索（Agentic RAG）**、**Python 沙箱统计归因**、**MCP 协议工具解耦**、**Human-in-the-Loop（人工审批断点续跑）** 与 **离线自动化评测（Eval）**，构建可控、可观测、可量化的智能分析系统。

---

## 核心架构演进路线

```mermaid
flowchart LR
    U[User Query / SSE Client] --> API[FastAPI / CLI Entry]
    API --> ORCH[Agent Orchestrator<br/>Phase 1: Native Loop<br/>Phase 2: LangGraph Multi-Agent]
    ORCH --> SQL[SQL Analyst<br/>sqlglot AST Guardrail + Reflection]
    ORCH --> RAG[Knowledge RAG<br/>Hybrid BM25 + Vector + Citations]
    ORCH --> PY[Python Sandbox<br/>Stats & Charts - Phase 2]
    ORCH --> HITL[HITL Ticket Action<br/>Checkpoint Interrupt - Phase 3]
    SQL & RAG & HITL --> MCP[MCP Tool Layer - Phase 2]
    ORCH --> OBS[Trace & Token Budget Guard<br/>Observability + Offline Eval]
```

### 阶段规划（Roadmap）

- [x] **Phase 1：工程底座 + 仿真业务数据 + 手写原生 Tool-Calling Agent Loop**
  - 不依赖重型编排框架，手写可控 ReAct / Tool-Calling 循环（支持多步反思自纠错、超大工具输出裁剪、步数与 Token 预算护栏）。
  - 基于 `sqlglot` 的 **AST 级 SQL 安全护栏**（严禁多语句/DDL/DML/PRAGMA/越权表，自动注入与钳制 `LIMIT`）+ SQLite URI `mode=ro` 双重只读隔离。
  - 可复现的 6 表电商运营数据库（`users`, `products`, `orders`, `order_items`, `returns`, `logistics_events`）与企业指标口径/SOP/运营事件知识库。
  - 结构化 `AgentRunTrace` 全链路耗时与 Token 统计 + `Rich` 终端交互界面 + 完整 `pytest` 单元测试。
- [ ] **Phase 2：LangGraph 多智能体编排 + 标准 MCP Server/Client + 混合检索 RAG + Python 分析沙箱**
- [ ] **Phase 3：FastAPI + SSE 流式后端 + Checkpointer 持久化 + HITL 工单审批 + Web 工作台 + 双层记忆**
- [ ] **Phase 4：可观测性面板（Langfuse 兼容）+ 离线评测框架（Eval Pipeline）与量化优化报告**

---

## 快速开始

### 1. 环境准备（使用 `uv`）

```bash
# 克隆仓库
git clone https://github.com/yzz1208/bizpulse-agent.git
cd bizpulse-agent

# 安装依赖（如需避免占用 Windows C 盘，可提前设置 UV_CACHE_DIR=F:\.uv\cache）
uv sync --extra dev
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入任意 OpenAI 兼容接口（支持 Xiaomi MiMo、DeepSeek、通义千问 Qwen、OpenAI、Ollama 等）：

```bash
cp .env.example .env
```

```env
LLM_BASE_URL=https://api.xiaomimimo.com/v1
LLM_API_KEY=your-api-key-here
LLM_MODEL=mimo-v2.6-flash
```

### 3. 初始化业务数据库并运行 Agent

```bash
# 生成可复现的企业仿真数据库 (data/bizpulse.db)
uv run bizpulse seed --force

# 单次复杂业务分析查询
uv run bizpulse ask "分析 2026 年 Q3 华东区净 GMV 和退货率变化，结合公司指标口径和内部文档找出核心原因，并给出承运商切换建议。"

# 启动多轮交互式分析终端
uv run bizpulse chat
```

### 4. 运行测试与代码检查

```bash
uv run pytest -v
uv run ruff check src tests
```

---

## 项目目录结构

```text
bizpulse-agent/
├── data/
│   └── knowledge/              # 企业指标口径手册、售后 SOP、运营简报
├── src/bizpulse/
│   ├── config.py               # Pydantic Settings 类型安全配置
│   ├── db/                     # 确定性数据生成器 + 只读 SQLite 引擎
│   ├── guardrails/             # sqlglot AST 级 SQL 安全护栏
│   ├── llm/                    # OpenAI 兼容 LLM 封装（Token/延迟遥测）
│   ├── tools/                  # Pydantic ToolRegistry + 内置工具集
│   ├── agent/                  # 原生 Tool-Calling Loop + Trace 模型
│   └── cli.py                  # Rich 交互式 CLI
└── tests/                      # 护栏安全测试、数据测试、Agent 反思与预算测试
```
