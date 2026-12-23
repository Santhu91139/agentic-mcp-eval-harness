# Knowledge Placement Decisions: Prompt vs. RAG vs. Structured Knowledge

| Fact Type | Storage Layer | Reasoning |
| :--- | :--- | :--- |
| Agent behavior, safety rules, output schema | **System Prompt** | Always needed on every turn; small, stable, low-latency. |
| Runbooks, troubleshooting policies, evolving docs | **Chroma RAG Index** | Too large to stuff into every prompt; updated independently of code. |
| Live service health, open incident tickets | **MCP Tools (REST/DB)** | Mutable operational state; must be fetched live, never cached in prompts or vectors. |
| Exact entity hierarchies & allowed transitions | **Structured Schema / Ontology** | Prevents hallucinated relationships; deterministic validation. |

## Chunking Strategy Trade-offs
- **Sentence chunking (default):** Keeps runbook procedures and safety rules intact so steps are not cut mid-sentence.
- **Fixed-size overlapping chunking:** Useful for dense logs or unpunctuated transcripts where sentence boundaries do not exist.