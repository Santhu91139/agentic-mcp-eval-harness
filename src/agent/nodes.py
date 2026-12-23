from src.agent.state import AgentState, RouteType
from src.mcp_server.data_sources import EnterpriseDataSource
from src.mcp_server.server import (
    lookup_service_status_impl,
    query_incident_tickets_impl,
)
from src.rag.pipeline import RAGPipeline

KNOWN_SERVICES: tuple[str, ...] = ("payments-api", "auth-service", "rag-indexer")


def _extract_service(query: str) -> str | None:
    lowered = query.lower()
    for svc in KNOWN_SERVICES:
        if svc in lowered:
            return svc
    return None


def _append_trace(state: AgentState, node_name: str) -> list[str]:
    return [*state.get("trace", []), node_name]


def classify_intent(state: AgentState) -> dict[str, object]:
    """Classify the user query into an execution route and extract target service."""
    query = state.get("query", "").lower()
    service_name = _extract_service(query)

    route: RouteType
    if any(k in query for k in ("status", "health", "uptime", "latency")):
        route = "service_status"
    elif any(k in query for k in ("incident", "ticket", "outage", "open")):
        route = "incidents"
    elif any(
        k in query
        for k in ("runbook", "policy", "chunk", "oauth", "webhook", "rag", "retry", "prompt")
    ):
        route = "rag_policy"
    else:
        route = "unknown"

    return {
        "route": route,
        "service_name": service_name,
        "failure_layer": "none",
        "trace": _append_trace(state, "classify_intent"),
    }


def make_mcp_status_node(source: EnterpriseDataSource | None = None):
    """Build the service-status MCP tool node with optional injectable source."""

    async def call_mcp_status(state: AgentState) -> dict[str, object]:
        service_name = state.get("service_name") or ""
        api_token = state.get("api_token", "")
        trace = _append_trace(state, "call_mcp_status")

        if not service_name:
            return {
                "tool_response": None,
                "failure_layer": "agent",
                "trace": trace,
            }

        resp = await lookup_service_status_impl(
            service_name=service_name,
            api_token=api_token,
            source=source,
        )
        failure = "none" if resp.ok else "tool"
        return {
            "tool_response": resp.model_dump(),
            "failure_layer": failure,
            "trace": trace,
        }

    return call_mcp_status


def make_mcp_incidents_node(source: EnterpriseDataSource | None = None):
    """Build the incident-tickets MCP tool node with optional injectable source."""

    async def call_mcp_incidents(state: AgentState) -> dict[str, object]:
        api_token = state.get("api_token", "")
        service_name = state.get("service_name")
        status_filter = "open" if "open" in state.get("query", "").lower() else None
        trace = _append_trace(state, "call_mcp_incidents")

        resp = await query_incident_tickets_impl(
            api_token=api_token,
            service_name=service_name,
            status=status_filter,
            source=source,
        )
        failure = "none" if resp.ok else "tool"
        return {
            "tool_response": resp.model_dump(),
            "failure_layer": failure,
            "trace": trace,
        }

    return call_mcp_incidents


def make_rag_node(rag: RAGPipeline):
    """Build the RAG retrieval node backed by a Chroma pipeline."""

    def retrieve_rag(state: AgentState) -> dict[str, object]:
        query = state.get("query", "")
        trace = _append_trace(state, "retrieve_rag")
        hits = rag.retrieve(query, top_k=2)
        if not hits:
            return {
                "rag_context": [],
                "failure_layer": "data",
                "trace": trace,
            }
        return {
            "rag_context": [h.model_dump() for h in hits],
            "failure_layer": "none",
            "trace": trace,
        }

    return retrieve_rag


def synthesize_answer(state: AgentState) -> dict[str, object]:
    """Generate a deterministic, grounded final response from tool or RAG state."""
    route = state.get("route", "unknown")
    failure_layer = state.get("failure_layer", "none")
    trace = _append_trace(state, "synthesize_answer")

    if failure_layer == "tool":
        tool_resp = state.get("tool_response") or {}
        err_type = tool_resp.get("error_type", "unknown_error")
        err_msg = tool_resp.get("error_message", "Tool call failed.")
        return {
            "final_answer": f"Tool failure ({err_type}): {err_msg}",
            "trace": trace,
        }

    if failure_layer == "data":
        return {
            "final_answer": "No relevant knowledge base entries were found for this query.",
            "trace": trace,
        }

    if route == "service_status":
        tool_resp = state.get("tool_response") or {}
        data = tool_resp.get("data")
        if not isinstance(data, dict):
            return {
                "final_answer": "Could not identify which service status to check.",
                "failure_layer": "agent",
                "trace": trace,
            }
        if not data.get("found", False):
            return {
                "final_answer": f"Service '{data.get('service')}' was not found.",
                "failure_layer": "data",
                "trace": trace,
            }
        return {
            "final_answer": (
                f"Service {data['service']} is {data['status']} "
                f"(latency: {data['latency_ms']}ms, uptime: {data['uptime_pct']}%)."
            ),
            "trace": trace,
        }

    if route == "incidents":
        tool_resp = state.get("tool_response") or {}
        data = tool_resp.get("data")
        if not isinstance(data, list) or not data:
            return {
                "final_answer": "No matching incident tickets found.",
                "trace": trace,
            }
        ids = ", ".join(str(item["ticket_id"]) for item in data)
        return {
            "final_answer": f"Found {len(data)} incident ticket(s): {ids}.",
            "trace": trace,
        }

    if route == "rag_policy":
        hits = state.get("rag_context", [])
        title = hits[0]["title"]
        combined_text = " ".join(str(h["text"]) for h in hits)
        return {
            "final_answer": f"[{title}] {combined_text}",
            "trace": trace,
        }

    return {
        "final_answer": (
            "I can help with service health status, incident tickets, "
            "or enterprise runbook and RAG policy questions."
        ),
        "failure_layer": "agent",
        "trace": trace,
    }