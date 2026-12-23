from typing import Any

from src.mcp_server.resilience import TransientToolError

_SERVICE_STATUS: dict[str, dict[str, Any]] = {
    "payments-api": {"status": "healthy", "latency_ms": 42, "uptime_pct": 99.98},
    "auth-service": {"status": "degraded", "latency_ms": 310, "uptime_pct": 98.75},
    "rag-indexer": {"status": "healthy", "latency_ms": 85, "uptime_pct": 99.91},
}

_INCIDENT_TICKETS: list[dict[str, Any]] = [
    {
        "ticket_id": "INC-101",
        "service": "auth-service",
        "severity": "high",
        "summary": "Elevated token-refresh latency after OAuth key rotation.",
        "status": "open",
    },
    {
        "ticket_id": "INC-102",
        "service": "payments-api",
        "severity": "low",
        "summary": "Intermittent timeout on webhook retry batch.",
        "status": "resolved",
    },
    {
        "ticket_id": "INC-103",
        "service": "rag-indexer",
        "severity": "medium",
        "summary": "Chunk overlap misconfiguration increased duplicate hits.",
        "status": "open",
    },
]


class EnterpriseDataSource:
    """Simulated REST API + DB backend with optional transient failure injection."""

    def __init__(self, fail_times: int = 0) -> None:
        self._remaining_failures = fail_times

    def _maybe_fail(self) -> None:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise TransientToolError("Upstream 503: temporary service unavailability.")

    async def fetch_service_status(self, service_name: str) -> dict[str, Any]:
        """Simulate a REST API lookup for a service's live health."""
        self._maybe_fail()
        record = _SERVICE_STATUS.get(service_name.lower())
        if record is None:
            return {"service": service_name, "status": "unknown", "found": False}
        return {"service": service_name.lower(), "found": True, **record}

    async def query_incidents(
        self,
        service_name: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Simulate a parameterized database query for incident tickets."""
        self._maybe_fail()
        results = _INCIDENT_TICKETS
        if service_name:
            results = [r for r in results if r["service"] == service_name.lower()]
        if status:
            results = [r for r in results if r["status"] == status.lower()]
        return [dict(r) for r in results]