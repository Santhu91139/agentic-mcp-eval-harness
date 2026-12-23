import pytest

from src.config import get_settings
from src.mcp_server.data_sources import EnterpriseDataSource
from src.mcp_server.server import (
    lookup_service_status_impl,
    query_incident_tickets_impl,
)


@pytest.mark.asyncio
async def test_service_status_happy_path() -> None:
    token = get_settings().mcp_api_token
    resp = await lookup_service_status_impl("payments-api", token)
    assert resp.ok is True
    assert resp.attempts == 1
    assert isinstance(resp.data, dict)
    assert resp.data["status"] == "healthy"


@pytest.mark.asyncio
async def test_service_status_rejects_invalid_token() -> None:
    resp = await lookup_service_status_impl("payments-api", "wrong-token")
    assert resp.ok is False
    assert resp.error_type == "auth_error"


@pytest.mark.asyncio
async def test_service_status_recovers_after_transient_failures() -> None:
    token = get_settings().mcp_api_token
    flaky_source = EnterpriseDataSource(fail_times=2)
    resp = await lookup_service_status_impl(
        "auth-service",
        token,
        source=flaky_source,
        max_retries=3,
        base_delay=0.01,
    )
    assert resp.ok is True
    assert resp.attempts == 3
    assert isinstance(resp.data, dict)
    assert resp.data["status"] == "degraded"


@pytest.mark.asyncio
async def test_service_status_exhausts_retries() -> None:
    token = get_settings().mcp_api_token
    down_source = EnterpriseDataSource(fail_times=5)
    resp = await lookup_service_status_impl(
        "auth-service",
        token,
        source=down_source,
        max_retries=3,
        base_delay=0.01,
    )
    assert resp.ok is False
    assert resp.error_type == "transient_exhausted"
    assert resp.attempts == 3


@pytest.mark.asyncio
async def test_query_incidents_filters_correctly() -> None:
    token = get_settings().mcp_api_token
    resp = await query_incident_tickets_impl(token, service_name="auth-service", status="open")
    assert resp.ok is True
    assert isinstance(resp.data, list)
    assert len(resp.data) == 1
    assert resp.data[0]["ticket_id"] == "INC-101"