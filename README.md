# BizPulse Agent — 企业级多智能体数据分析与运营决策平台

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-blueviolet.svg)](https://docs.astral.sh/uv/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph%20HITL-orange.svg)](https://github.com/langchain-ai/langgraph)
[![MCP v2](https://img.shields.io/badge/protocol-MCP%20v2-teal.svg)](https://modelcontextprotocol.io/)
[![FastAPI SSE](https://img.shields.io/badge/backend-FastAPI%20SSE-009688.svg)](https://fastapi.tiangolo.com/)
[![SQL Guardrails](https://img.shields.io/badge/security-sqlglot%20AST-green.svg)](https://github.com/tobymao/sqlglot)

**BizPulse Agent** 是一个面向生产级后端工程实践的 AI Agent 平台，完整覆盖企业商业分析与运营决策闭环：**LangGraph 多智能体编排**、**标准 MCP v2 工具解耦**、**AST 级 SQL 安全护栏 + Reflection 自纠错**、**Hybrid RAG（BM25 + 向量 + RRF 融合）**、**AST 隔离 Python 统计可视化沙箱**、**SQLite Checkpointer 状态持久化 + Human-in-the-Loop（人工审批断点续跑）**、**双层记忆与上下文压缩**、**FastAPI + SSE 实时交互工作台**。

---

## 核心架构

```mermaid
flowchart LR
    UI[Web Workbench / CLI] -->|POST SSE /api/chat/stream| API[FastAPI Async Server]
    API -->|Resume Command| API
    API --> MEM[(Dual-Layer Memory & State DB<br/>Rolling Compaction / Long-Term Prefs / Tickets / Traces)]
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
    HITL -->|Human Approve / Edit / Reject| MEM

    subgraph ToolLayer ["Transport-Agnostic Tool Layer (Direct OR MCP v2 stdio JSON-RPC)"]
        MCP[BizPulse MCPServer<br/>5 Tools + 2 Resources]
    end
    RAG -.-> MCP
    SQL -.-> MCP
    PY -.-> MCP
```

---

## 阶段演进（Roadmap）

- [x] **Phase 1：工程底座 + 仿真业务数据 + 手写原生 Tool-Calling Agent Loop**
  - 不依赖框架手写 ReAct / Tool-Calling 循环（Reflection 自纠错、工具大结果截断、步数与 Token 预算护栏）。
  - 基于 `sqlglot` 的 **AST 级 SQL 安全护栏** + SQLite `mode=ro` 双重只读隔离。
- [x] **Phase 2：LangGraph 多智能体编排 + 标准 MCP v2 Server/Client + Hybrid RAG + Python 沙箱**
  - `StateGraph` 专家分工与条件路由；标准 `MCPServer` + 持久化 `MCPToolBridge`；BM25 + 向量 + RRF 混合检索；AST 隔离 Python 统计与出图沙箱。
- [x] **Phase 3：FastAPI + SSE 后端 + Checkpointer HITL 审批闭环 + 双层记忆 + Web 工作台**
  - **真·断点审批（HITL）**：基于 `SqliteSaver` Checkpointer 与 LangGraph `interrupt()` / `Command(resume=...)`，高危运营写操作自动挂起，人工批准/编辑参数/驳回后**零额外 LLM 调用瞬时断点续跑**。
  - **双层记忆与上下文压缩**：跨会话长期偏好记忆（支持自动捕获与 CRUD）+ 长对话自动滚动压缩（Rolling Summary）+ 刷新恢复会话状态。
  - **FastAPI 异步 SSE 服务 + 现代三栏 Web 工作台**：实时流式展示节点链路、工具调用、内嵌统计图表、可编辑 HITL 审批卡片、Trace 历史可观测性面板。
- [ ] **Phase 4：可观测性增强 + 离线自动化评测框架（Eval Pipeline）与 v1 vs v2 量化优化报告**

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

### 3. 启动 Web 工作台（推荐）

```bash
# 1. 初始化企业仿真数据库 (data/bizpulse.db)
uv run bizpulse seed --force

# 2. 启动 FastAPI SSE 后端 + Web 交互工作台（可选 --use-mcp 启用 MCP v2 协议）
uv run bizpulse serve --port 8000 --use-mcp
# 浏览器打开 http://127.0.0.1:8000
```

### 4. CLI 命令行与 MCP Server

```bash
# LangGraph 多智能体 + MCP v2 + Python 沙箱画图
uv run bizpulse ask --use-mcp "分析 2026 年 8-9 月华东区三家承运商的破损率与退款损失，并画对比图"

# 对比 Phase 1 手写原生 Agent Loop
uv run bizpulse ask --mode native "查询公司净 GMV 与退货率 P1 预警口径"

# 独立启动 MCP Server（支持接入 Claude Desktop / Cursor 等外部客户端）
uv run bizpulse mcp-serve
```

### 5. 运行完整测试与代码检查

```bash
uv run pytest -v
uv run ruff check src tests
```

---

## 项目目录结构

```text
bizpulse-agent/
├── data/
│   └── knowledge/                  # 企业指标口径手册、售后 SOP、运营简报
├── src/bizpulse/
│   ├── config.py                   # Pydantic Settings 类型安全配置
│   ├── db/                         # 确定性数据生成器 + 只读 SQLite 引擎
│   ├── guardrails/                 # sqlglot AST 级 SQL 安全护栏
│   ├── rag/                        # Hybrid RAG (BM25 + Dense Vector + RRF)
│   ├── sandbox/                    # AST 校验 + 密钥隔离 Python 统计与画图沙箱
│   ├── mcp_server/                 # 标准 MCP v2 Server & 持久化 stdio Client Bridge
│   ├── memory/                     # 双层记忆、滚动上下文压缩、工单与 Trace 持久化
│   ├── graph/                      # LangGraph 多智能体 + SqliteSaver Checkpointer + HITL
│   ├── api/                        # FastAPI SSE 后端 + REST 接口 + Web Workbench UI
│   ├── llm/                        # OpenAI 兼容流式聚合 LLM 客户端
│   ├── tools/                      # Pydantic ToolRegistry + 内置工具集
│   ├── agent/                      # Phase 1 原生手写 Tool-Calling Loop + Trace 模型
│   └── cli.py                      # Rich CLI (serve / ask / chat / mcp-serve / seed)
└── tests/                          # 护栏、RAG、沙箱、MCP、LangGraph、HITL、FastAPI SSE 全套测试
```
