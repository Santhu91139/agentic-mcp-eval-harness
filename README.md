# Agentic Workflow & MCP Evaluation Harness

A modular, tested Python reference project combining a **LangGraph** multi-step agent, an **MCP (Model Context Protocol)** tool server with auth and exponential-backoff retries, a **Chroma** RAG pipeline, and a **`pytest` golden-dataset evaluation harness** running in **GitHub Actions CI**.

## Why This Project Exists
Most agent demos stop at wiring up a prompt and a chain. This repository focuses on production reliability:
- **Typed State & Conditional Routing:** `LangGraph` `StateGraph` with explicit route classification, execution traces, and failure-layer attribution (`agent`, `tool`, `data`).
- **Resilient MCP Tool Server:** Auth token validation, structured `ToolResponse` envelopes, transient failure injection, and exponential-backoff retries.
- **Configurable RAG Pipeline:** `Chroma` vector search with selectable `sentence` vs. `fixed_size` chunking and documented knowledge placement rules ([`docs/knowledge_decisions.md`](docs/knowledge_decisions.md)).
- **Automated Regression Evals in CI:** Parameterized `pytest` golden dataset validating routes, traces, grounded output, and failure attribution on every push—running offline without paid API keys.

## Repository Structure
```text
src/
  config.py              # Typed pydantic-settings configuration
  mcp_server/            # MCP tool server, auth, retry backoff, data sources
  rag/                   # Chunking strategies, sample corpus, Chroma pipeline
  agent/                 # LangGraph state, nodes, and compiled workflow
tests/                   # Unit tests for MCP server, RAG, and agent routing
evals/
  golden_datasets/       # JSON golden evaluation cases
  test_golden_evals.py   # Parameterized pytest evaluation harness
docs/
  knowledge_decisions.md # Prompt vs. RAG vs. MCP vs. ontology trade-offs
.github/workflows/ci.yml # Ruff linting + unit tests + golden evals
```

# Quickstart (Windows PowerShell)
```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

ruff check src tests evals
pytest tests/ evals/
```

# Failure-Layer Attribution
```text
Every evaluation case asserts a failure_layer so regressions pinpoint the root cause:
none: Correct route, tool/RAG execution, and grounded answer.
agent: Missing entity extraction or unroutable intent.
tool: Auth rejection (auth_error) or retry exhaustion (transient_exhausted).
data: Empty retrieval or missing knowledge base record.
```