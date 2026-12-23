import json
from pathlib import Path
from typing import Any

import pytest

from src.agent.graph import run_agent
from src.mcp_server.data_sources import EnterpriseDataSource

GOLDEN_PATH = Path(__file__).parent / "golden_datasets" / "agent_eval_cases.json"


def _load_golden_cases() -> list[dict[str, Any]]:
    raw = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, list) and raw, "Golden dataset must be a non-empty list."
    return raw


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _load_golden_cases(), ids=lambda c: str(c["id"]))
async def test_golden_agent_eval(case: dict[str, Any]) -> None:
    """Validate route, trace, failure-layer attribution, and grounded output."""
    state = await run_agent(
        case["query"],
        api_token=case.get("api_token"),
    )

    assert state["route"] == case["expected_route"], (
        f"[{case['id']}] wrong route: got {state['route']}, expected {case['expected_route']}"
    )
    assert state["trace"] == case["expected_trace"], (
        f"[{case['id']}] trace mismatch: got {state['trace']}, expected {case['expected_trace']}"
    )
    assert state["failure_layer"] == case["expected_failure_layer"], (
        f"[{case['id']}] failure_layer mismatch: "
        f"got {state['failure_layer']}, expected {case['expected_failure_layer']}"
    )

    answer = state["final_answer"]
    for snippet in case["must_contain"]:
        assert snippet.lower() in answer.lower(), (
            f"[{case['id']}] expected '{snippet}' in answer: {answer}"
        )


@pytest.mark.asyncio
async def test_eval_recovers_from_transient_tool_failures() -> None:
    """Agent should succeed when MCP tool recovers within retry budget."""
    flaky = EnterpriseDataSource(fail_times=2)
    state = await run_agent("Check health status of payments-api", source=flaky)
    assert state["failure_layer"] == "none"
    assert state["tool_response"] is not None
    assert state["tool_response"]["attempts"] == 3
    assert "healthy" in state["final_answer"].lower()


@pytest.mark.asyncio
async def test_eval_attributes_exhausted_retries_to_tool_layer() -> None:
    """Agent should attribute exhausted retries cleanly to the tool layer."""
    down = EnterpriseDataSource(fail_times=5)
    state = await run_agent("Check health status of auth-service", source=down)
    assert state["failure_layer"] == "tool"
    assert "transient_exhausted" in state["final_answer"]