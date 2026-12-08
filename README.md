# BizPulse Agent — 企业级多智能体数据分析与运营决策平台

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-blueviolet.svg)](https://docs.astral.sh/uv/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![MCP v2](https://img.shields.io/badge/protocol-MCP%20v2-teal.svg)](https://modelcontextprotocol.io/)
[![SQL Guardrails](https://img.shields.io/badge/security-sqlglot%20AST-green.svg)](https://github.com/tobymao/sqlglot)

**BizPulse Agent** 是一个面向生产级后端工程实践的 AI Agent 项目，解决企业真实商业分析与运营决策场景：结合 **LangGraph 多智能体编排**、**标准 MCP v2 工具解耦**、**AST 级 SQL 安全护栏 + Reflection 自纠错**、**Hybrid RAG（BM25 + 向量 + RRF 融合）**、**AST 隔离 Python 统计可视化沙箱**，并向 **Human-in-the-Loop（人工审批断点续跑）**、**FastAPI + SSE 流式服务** 与 **离线自动化评测（Eval）** 演进。

---

## 核心架构

```mermaid
flowchart LR
    U[User Query / CLI / SSE] --> PLAN[Planner & Router<br/>Structured Intent Plan]
    PLAN -->|blocked_unsafe| SYN[Synthesizer<br/>Executive Report]
    PLAN -->|need_rag| RAG[RAG Specialist<br/>BM25 + Dense Vector + RRF]
    RAG -->|need_sql| SQL[SQL Analyst<br/>sqlglot AST Guard + Reflection]
    RAG -->|knowledge_only| SYN
    PLAN -->|sql_only| SQL
    SQL -->|need_sandbox| PY[Python Sandbox Agent<br/>AST Guard + Subprocess + Matplotlib]
    SQL -->|no_sandbox| SYN
    PY --> SYN
    SYN --> OUT[Grounded Report + Citations + PNG Charts + Trace]

    subgraph Tool Layer ["Transport-Agnostic Tool Layer (Direct OR MCP v2 stdio JSON-RPC)"]
        MCP[BizPulse MCPServer<br/>list_tables / describe_table / run_readonly_sql<br/>search_knowledge_docs / run_python_analysis]
    end
    RAG -.-> MCP
    SQL -.-> MCP
    PY -.-> MCP
```

---

## 阶段演进（Roadmap）

- [x] **Phase 1：工程底座 + 仿真业务数据 + 手写原生 Tool-Calling Agent Loop**
  - 不依赖编排框架手写 ReAct / Tool-Calling 循环（Reflection 自纠错、工具输出截断、Token 预算与步数护栏）。
  - 基于 `sqlglot` 的 **AST 级 SQL 安全护栏** + SQLite `mode=ro` 双重只读隔离。
  - 可复现的 6 表电商运营数据库与企业指标口径/SOP/运营事件知识库。
- [x] **Phase 2：LangGraph 多智能体编排 + 标准 MCP v2 Server/Client + Hybrid RAG + Python 沙箱**
  - **LangGraph `StateGraph` 多智能体编排**：`Planner` → `RAG Specialist` → `SQL Analyst` → `Python Sandbox` → `Synthesizer` 条件路由（纯口径问答跳过 SQL、越权请求直接拦截、需要统计画图自动路由至沙箱）。
  - **标准 MCP v2 架构**：独立 `MCPServer`（stdio JSON-RPC 暴露 5 个工具 + 2 个 Resource）+ 持久化 `MCPToolBridge` 动态发现与调用，通过 `--use-mcp` 无缝切换直连与 MCP 协议模式。
  - **Hybrid RAG**：Markdown 层次语义分块 + 双语 `BM25Okapi` + 稠密向量余弦相似度（支持 OpenAI Embedding API，默认零依赖本地 TF-IDF 特征哈希向量）+ **RRF（Reciprocal Rank Fusion）** 融合重排。
  - **Python 隔离分析沙箱**：执行前 AST 静态白名单校验（阻断 `os/subprocess/open/eval/__subclasses__`）+ 剥离环境变量密钥的子进程隔离 + 超时控制 + `pandas/numpy/matplotlib` 自动出图。
- [ ] **Phase 3：FastAPI + SSE 流式后端 + Checkpointer 持久化 + HITL 工单审批 + Web 工作台 + 双层记忆**
- [ ] **Phase 4：可观测性面板（Langfuse 兼容）+ 离线评测框架（Eval Pipeline）与量化优化报告**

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

### 3. 运行示例

```bash
# 1. 初始化可复现的仿真业务数据库 (data/bizpulse.db)
uv run bizpulse seed --force

# 2. Phase 2 默认模式：LangGraph 多智能体（含 Hybrid RAG + SQL + Python 沙箱画图）
uv run bizpulse ask "分析 2026 年 7-9 月华东区退货率激增原因，算清 SwiftLine 省下的运费与赔掉的退款总账，并画一张各承运商破损率对比图。"

# 3. 通过标准 MCP v2 Server/Client (stdio JSON-RPC) 运行多智能体
uv run bizpulse ask --use-mcp "对比 2026 年 8-9 月华东区三家承运商的配送时效与破损率，给出切换建议。"

# 4. 对比 Phase 1 原生手写 Agent Loop
uv run bizpulse ask --mode native "查询公司净 GMV 与退货率 P1 预警口径"

# 5. 独立启动 MCP Server（可供 Claude Desktop / Cursor 等外部客户端接入）
uv run bizpulse mcp-serve

# 6. 多轮交互终端
uv run bizpulse chat --use-mcp
```

### 4. 运行完整测试与代码检查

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
│   ├── graph/                      # LangGraph 多智能体 StateGraph 与路由编排
│   ├── llm/                        # OpenAI 兼容流式聚合 LLM 客户端
│   ├── tools/                      # Pydantic ToolRegistry + 内置工具集
│   ├── agent/                      # Phase 1 原生手写 Tool-Calling Loop + Trace 模型
│   └── cli.py                      # Rich CLI (支持 graph / native / --use-mcp / mcp-serve)
└── tests/                          # 护栏、Hybrid RAG、沙箱、MCP 集成、LangGraph 路由全套测试
```
