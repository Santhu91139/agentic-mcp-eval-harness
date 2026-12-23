import pytest

from src.agent.graph import run_agent


@pytest.mark.asyncio
async def test_agent_routes_service_status() -> None:
    state = await run_agent("What is the health status of payments-api?")
    assert state["route"] == "service_status"
    assert state["failure_layer"] == "none"
    assert state["trace"] == ["classify_intent", "call_mcp_status", "synthesize_answer"]
    assert "healthy" in state["final_answer"]


@pytest.mark.asyncio
async def test_agent_routes_open_incidents() -> None:
    state = await run_agent("Show open incident tickets for auth-service")
    assert state["route"] == "incidents"
    assert state["failure_layer"] == "none"
    assert state["trace"] == ["classify_intent", "call_mcp_incidents", "synthesize_answer"]
    assert "INC-101" in state["final_answer"]


@pytest.mark.asyncio
async def test_agent_routes_rag_runbook() -> None:
    state = await run_agent("What does the runbook say about OAuth key rotation?")
    assert state["route"] == "rag_policy"
    assert state["failure_layer"] == "none"
    assert state["trace"] == ["classify_intent", "retrieve_rag", "synthesize_answer"]
    assert "Auth Service OAuth Key Rotation Runbook" in state["final_answer"]


@pytest.mark.asyncio
async def test_agent_flags_tool_failure_on_bad_token() -> None:
    state = await run_agent(
        "Check health status of payments-api",
        api_token="invalid-token",
    )
    assert state["failure_layer"] == "tool"
    assert "auth_error" in state["final_answer"]