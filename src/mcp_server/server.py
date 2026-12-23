from mcp.server.mcpserver import MCPServer

from src.config import get_settings
from src.mcp_server.data_sources import EnterpriseDataSource
from src.mcp_server.resilience import (
    AuthError,
    ToolResponse,
    TransientToolError,
    retry_with_backoff,
    verify_auth_token,
)

mcp = MCPServer("agentic-enterprise-tools")
_default_source = EnterpriseDataSource()


async def lookup_service_status_impl(
    service_name: str,
    api_token: str,
    *,
    source: EnterpriseDataSource | None = None,
    max_retries: int | None = None,
    base_delay: float | None = None,
) -> ToolResponse:
    """Core typed implementation for service-status lookup with auth & retries."""
    settings = get_settings()
    data_source = source or _default_source
    retries = settings.mcp_max_retries if max_retries is None else max_retries
    delay = settings.mcp_retry_base_delay if base_delay is None else base_delay

    try:
        verify_auth_token(api_token, settings.mcp_api_token)
        data, attempts = await retry_with_backoff(
            lambda: data_source.fetch_service_status(service_name),
            max_retries=retries,
            base_delay=delay,
        )
        return ToolResponse(
            ok=True,
            source="rest_api:service_status",
            data=data,
            attempts=attempts,
        )
    except AuthError as exc:
        return ToolResponse(
            ok=False,
            source="rest_api:service_status",
            error_type="auth_error",
            error_message=str(exc),
        )
    except TransientToolError as exc:
        return ToolResponse(
            ok=False,
            source="rest_api:service_status",
            error_type="transient_exhausted",
            error_message=str(exc),
            attempts=retries,
        )


async def query_incident_tickets_impl(
    api_token: str,
    service_name: str | None = None,
    status: str | None = None,
    *,
    source: EnterpriseDataSource | None = None,
    max_retries: int | None = None,
    base_delay: float | None = None,
) -> ToolResponse:
    """Core typed implementation for incident-ticket DB queries with auth & retries."""
    settings = get_settings()
    data_source = source or _default_source
    retries = settings.mcp_max_retries if max_retries is None else max_retries
    delay = settings.mcp_retry_base_delay if base_delay is None else base_delay

    try:
        verify_auth_token(api_token, settings.mcp_api_token)
        data, attempts = await retry_with_backoff(
            lambda: data_source.query_incidents(service_name=service_name, status=status),
            max_retries=retries,
            base_delay=delay,
        )
        return ToolResponse(
            ok=True,
            source="db:incident_tickets",
            data=data,
            attempts=attempts,
        )
    except AuthError as exc:
        return ToolResponse(
            ok=False,
            source="db:incident_tickets",
            error_type="auth_error",
            error_message=str(exc),
        )
    except TransientToolError as exc:
        return ToolResponse(
            ok=False,
            source="db:incident_tickets",
            error_type="transient_exhausted",
            error_message=str(exc),
            attempts=retries,
        )


@mcp.tool()
async def lookup_service_status(service_name: str, api_token: str) -> dict[str, object]:
    """Check health status and latency for an enterprise service."""
    resp = await lookup_service_status_impl(service_name=service_name, api_token=api_token)
    return resp.model_dump()


@mcp.tool()
async def query_incident_tickets(
    api_token: str,
    service_name: str | None = None,
    status: str | None = None,
) -> dict[str, object]:
    """Query enterprise incident tickets filtered by service name or status."""
    resp = await query_incident_tickets_impl(
        api_token=api_token,
        service_name=service_name,
        status=status,
    )
    return resp.model_dump()


if __name__ == "__main__":
    mcp.run()