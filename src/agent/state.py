from typing import Any, Literal, TypedDict

RouteType = Literal["service_status", "incidents", "rag_policy", "unknown"]
FailureLayer = Literal["none", "agent", "tool", "data"]


class AgentState(TypedDict, total=False):
    """Typed state shared across LangGraph workflow nodes."""

    query: str
    api_token: str
    route: RouteType
    service_name: str | None
    tool_response: dict[str, Any] | None
    rag_context: list[dict[str, Any]]
    final_answer: str
    failure_layer: FailureLayer
    trace: list[str]