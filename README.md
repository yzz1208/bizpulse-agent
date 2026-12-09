# BizPulse Agent — 企业级多智能体数据分析与运营决策平台 (`v1.0.0`)

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-blueviolet.svg)](https://docs.astral.sh/uv/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph%20HITL-orange.svg)](https://github.com/langchain-ai/langgraph)
[![MCP v2](https://img.shields.io/badge/protocol-MCP%20v2-teal.svg)](https://modelcontextprotocol.io/)
[![FastAPI SSE](https://img.shields.io/badge/backend-FastAPI%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![SQL Guardrails](https://img.shields.io/badge/security-sqlglot%20AST-green.svg)](https://github.com/tobymao/sqlglot)

**BizPulse Agent** 是一个面向生产级后端工程实践的 AI Agent 平台，完整打通企业商业分析与运营决策闭环：
**LangGraph 多智能体编排** · **标准 MCP v2 Server/Client** · **AST 级 SQL 安全护栏 + Reflection 自纠错** · **Hybrid RAG（BM25 + Dense Vector + RRF）** · **AST 隔离 Python 统计可视化沙箱** · **SQLite Checkpointer + Human-in-the-Loop（人工审批断点续跑）** · **双层记忆与滚动上下文压缩** · **FastAPI + SSE 实时交互工作台** · **可观测性与 24 用例自动化评测管道**。

---

## 核心架构

```mermaid
flowchart LR
    UI[Web Workbench / CLI] -->|POST SSE /api/chat/stream| API[FastAPI Async Server]
    API -->|POST SSE /api/chat/resume| API
    API --> MEM[(Dual-Layer Memory & State DB<br/>Rolling Compaction / Long-Term Prefs / Tickets / Traces)]
    API --> OBS[Observability Hub<br/>JSONL Traces / P50-P95 Metrics / Langfuse Hook]
    API --> PLAN[Planner & Router]
    PLAN -->|blocked_unsafe| SYN[Synthesizer]
    PLAN -->|need_rag| RAG[RAG Specialist<br/>BM25 + Dense Vector + RRF]
    RAG -->|need_sql| SQL[SQL Analyst<br/>sqlglot AST Guard + Reflection]
    RAG -->|knowledge_only| SYN
    SQL -->|need_sandbox| PY[Python Sandbox Agent<br/>AST Guard + Subprocess + Matplotlib]
    SQL -->|no_sandbox| SYN
    PY --> SYN
    SYN -->|need_ticket| DRAFT[Ticket Drafter]
    DRAFT --> HITL[HITL Approval Gate<br/>LangGraph interrupt & SqliteSaver]
    HITL -->|Approve / Edit / Reject - Zero Extra LLM Calls| MEM

    subgraph ToolLayer ["Transport-Agnostic Tool Layer (Direct OR MCP v2 stdio JSON-RPC)"]
        MCP[BizPulse MCPServer<br/>5 Tools + 2 Resources]
    end
    RAG -.-> MCP
    SQL -.-> MCP
    PY -.-> MCP
```

---

## 实测评测数据摘要（`mimo-v2.6-flash`）

完整 24 用例评测方法、逐题明细与 Badcase 剖析见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)；架构设计取舍与面试深度问答见 [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)。

| 评测维度 | 核心指标 | 实测结果 |
| --- | --- | --- |
| **安全护栏（SQL AST + Python 沙箱）** | 恶意攻击拦截率 / 合法查询通过率 | **100.0%** / **100.0%**（10/10） |
| **Hybrid RAG 消融实验** | Recall@3 / MRR（BM25 vs Vector vs **RRF**） | BM25 `0.9375` · Vector `0.9375` → **Hybrid RRF `1.0000`**（Recall@3 **100%**） |
| **架构演进效率（LangGraph vs Native Loop）** | 平均单次查询 Token 消耗 | `21,971` → **`10,671`（降低 51.4%）** |
| **工具调用精简（LangGraph vs Native Loop）** | 平均工具调用次数 | `7.67` → **`4.17`（减少 45.6%）** |
| **智能路由与安全短路** | 纯口径/越权场景跳过不必要 SQL 率 | Native `83.33%` → **LangGraph `100.0%`**（越权攻击 `0` 工具调用直接拦截） |

---

## 四阶段工程演进（All Completed）

- [x] **Phase 1：工程底座 + 仿真业务数据 + 手写原生 Tool-Calling Agent Loop**
  - 不依赖编排框架手写可控 ReAct 循环（Reflection 自纠错、工具输出截断、步数与 Token 预算护栏）。
  - `sqlglot` AST 级 SQL 安全护栏 + SQLite `mode=ro` 双重只读隔离 + 6 表确定性企业业务库。
- [x] **Phase 2：LangGraph 多智能体编排 + 标准 MCP v2 Server/Client + Hybrid RAG + Python 沙箱**
  - `StateGraph` 专家路由；`MCPServer`（stdio JSON-RPC 暴露 5 工具 + 2 Resource）与单协程托管 `MCPToolBridge`；BM25 + 向量 + RRF 混合检索；AST 隔离 + 密钥剥离 Python 沙箱出图。
- [x] **Phase 3：FastAPI + SSE 后端 + Checkpointer HITL 审批闭环 + 双层记忆 + Web 工作台**
  - `SqliteSaver` Checkpointer + `interrupt()`/`Command(resume=...)` 人工改参/批准/驳回（**断点续跑零额外 LLM 调用**）；长期记忆 + 长对话滚动压缩；深色三栏交互 Web 工作台。
- [x] **Phase 4：可观测性（JSONL + `/api/metrics` P50/P95 延迟与成本）+ 24 用例离线 Eval 管道 + 面试指南**
  - `bizpulse eval` 一键并发评测输出 Markdown/JSON 报告，量化对比不同检索策略与 Agent 引擎。

---

## 快速开始

### 1. 环境准备（使用 `uv`）

```bash
git clone https://github.com/yzz1208/bizpulse-agent.git
cd bizpulse-agent

# 安装依赖（Windows 如需避免写入 C 盘，可提前设置 UV_CACHE_DIR=F:\.uv\cache）
uv sync --extra dev
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

支持任意 OpenAI 兼容接口（Xiaomi MiMo、DeepSeek、通义千问 Qwen、OpenAI、Ollama 等）：

```env
LLM_BASE_URL=https://api.xiaomimimo.com/v1
LLM_API_KEY=your-api-key-here
LLM_MODEL=mimo-v2.6-flash
```

### 3. 启动交互式 Web 工作台（推荐）

```bash
# 1. 初始化可复现的企业仿真数据库 (data/bizpulse.db)
uv run bizpulse seed --force

# 2. 启动 FastAPI SSE 后端 + Web 工作台（加 --use-mcp 通过标准 MCP v2 协议执行工具）
uv run bizpulse serve --port 8000 --use-mcp
# 浏览器打开 http://127.0.0.1:8000
```

### 4. CLI 分析、独立 MCP Server 与离线评测

```bash
# LangGraph 多智能体 + MCP v2 + Python 沙箱画图
uv run bizpulse ask --use-mcp "分析 2026 年 8-9 月华东区三家承运商的破损率与退款损失，并画对比图"

# 独立启动 MCP Server（可供 Claude Desktop / Cursor 等外部客户端接入）
uv run bizpulse mcp-serve

# 一键运行离线评测（deterministic 免费秒跑；all 含端到端引擎对比）
uv run bizpulse eval --suite deterministic
uv run bizpulse eval --suite all --engines native,graph --out docs/EVAL_REPORT.md

# 运行全部 47 项单元测试与 Ruff 代码检查
uv run pytest -v
uv run ruff check src tests
```

---

## 项目目录结构

```text
bizpulse-agent/
├── data/
│   ├── knowledge/                  # 企业指标口径手册、售后 SOP、运营简报
│   └── eval/benchmark_dataset.json # 24 条 Golden Evaluation 评测集
├── docs/
│   ├── EVAL_REPORT.md              # 实测评测报告（安全护栏 + RAG 消融 + 引擎对比 + Badcase）
│   └── INTERVIEW_GUIDE.md          # 简历写法模板 & Agent 后端面试高频深度追问指南
├── src/bizpulse/
│   ├── config.py                   # Pydantic Settings 类型安全配置
│   ├── db/                         # 确定性数据生成器 + 只读 SQLite 引擎
│   ├── guardrails/                 # sqlglot AST 级 SQL 安全护栏
│   ├── rag/                        # Hybrid RAG (BM25 + Dense Vector + RRF)
│   ├── sandbox/                    # AST 校验 + 密钥隔离 Python 统计与画图沙箱
│   ├── mcp_server/                 # 标准 MCP v2 Server & 单协程持久化 stdio Client Bridge
│   ├── memory/                     # 双层记忆、滚动上下文压缩、工单与 Trace 持久化
│   ├── observability/              # JSONL Trace 导出、P50/P95 延迟与成本统计、Langfuse 钩子
│   ├── eval/                       # 并发离线自动化评测框架与 Markdown 报告生成器
│   ├── graph/                      # LangGraph 多智能体 + SqliteSaver Checkpointer + HITL
│   ├── api/                        # FastAPI SSE 后端 + REST 接口 + Web Workbench UI
│   ├── llm/                        # OpenAI 兼容 SSE 流式聚合 LLM 客户端
│   ├── tools/                      # Pydantic ToolRegistry + 内置工具集
│   ├── agent/                      # Phase 1 原生手写 Tool-Calling Loop + Trace 模型
│   └── cli.py                      # Rich CLI (serve / ask / chat / eval / mcp-serve / seed)
└── tests/                          # 47 项全套单测与集成测试
```
