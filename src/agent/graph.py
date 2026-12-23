from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    classify_intent,
    make_mcp_incidents_node,
    make_mcp_status_node,
    make_rag_node,
    synthesize_answer,
)
from src.agent.state import AgentState
from src.config import get_settings
from src.mcp_server.data_sources import EnterpriseDataSource
from src.rag.pipeline import RAGPipeline
from src.rag.sample_corpus import SAMPLE_DOCUMENTS


def _route_after_classify(state: AgentState) -> str:
    route = state.get("route", "unknown")
    if route == "service_status":
        return "call_mcp_status"
    if route == "incidents":
        return "call_mcp_incidents"
    if route == "rag_policy":
        return "retrieve_rag"
    return "synthesize_answer"


def build_default_rag() -> RAGPipeline:
    """Create and populate an in-memory Chroma RAG pipeline with sample docs."""
    rag = RAGPipeline(collection_name="agent_enterprise_kb", in_memory=True)
    rag.ingest_documents(SAMPLE_DOCUMENTS, strategy="sentence", chunk_size=240)
    return rag


def build_agent_graph(
    *,
    rag: RAGPipeline | None = None,
    source: EnterpriseDataSource | None = None,
) -> Any:
    """Compile the LangGraph workflow with conditional routing."""
    rag_pipeline = rag or build_default_rag()

    graph = StateGraph(AgentState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("call_mcp_status", make_mcp_status_node(source=source))
    graph.add_node("call_mcp_incidents", make_mcp_incidents_node(source=source))
    graph.add_node("retrieve_rag", make_rag_node(rag_pipeline))
    graph.add_node("synthesize_answer", synthesize_answer)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        _route_after_classify,
        {
            "call_mcp_status": "call_mcp_status",
            "call_mcp_incidents": "call_mcp_incidents",
            "retrieve_rag": "retrieve_rag",
            "synthesize_answer": "synthesize_answer",
        },
    )
    graph.add_edge("call_mcp_status", "synthesize_answer")
    graph.add_edge("call_mcp_incidents", "synthesize_answer")
    graph.add_edge("retrieve_rag", "synthesize_answer")
    graph.add_edge("synthesize_answer", END)

    return graph.compile()


async def run_agent(
    query: str,
    *,
    api_token: str | None = None,
    rag: RAGPipeline | None = None,
    source: EnterpriseDataSource | None = None,
) -> AgentState:
    """Execute the compiled LangGraph agent on a single query."""
    token = get_settings().mcp_api_token if api_token is None else api_token
    app = build_agent_graph(rag=rag, source=source)
    result: AgentState = await app.ainvoke(
        {
            "query": query,
            "api_token": token,
            "trace": [],
        }
    )
    return result