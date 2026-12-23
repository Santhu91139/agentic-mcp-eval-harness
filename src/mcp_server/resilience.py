import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class ToolError(Exception):
    """Base error for MCP tool failures."""


class AuthError(ToolError):
    """Raised when an invalid or missing bearer/API token is provided."""


class TransientToolError(ToolError):
    """Raised for retryable upstream failures (e.g., timeouts, 503s)."""


class ToolResponse(BaseModel):
    """Structured response envelope returned by all MCP tools."""

    ok: bool
    source: str
    data: dict[str, Any] | list[dict[str, Any]] | None = None
    error_type: str | None = None
    error_message: str | None = None
    attempts: int = 1


def verify_auth_token(provided_token: str | None, expected_token: str) -> None:
    """Validate the caller's API token against the configured token."""
    if not provided_token or provided_token != expected_token:
        raise AuthError("Unauthorized: missing or invalid MCP API token.")


async def retry_with_backoff(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 0.25,
) -> tuple[T, int]:
    """Execute an async operation with exponential backoff on TransientToolError.

    Returns:
        Tuple of (result, total_attempts).
    """
    last_exc: TransientToolError | None = None
    for attempt in range(1, max_retries + 1):
        try:
            result = await operation()
            return result, attempt
        except TransientToolError as exc:
            last_exc = exc
            if attempt < max_retries:
                await asyncio.sleep(base_delay * (2 ** (attempt - 1)))

    assert last_exc is not None
    raise last_exc