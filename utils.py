"""Common utilities for security-assistant-for-hermes plugin."""
from __future__ import annotations

import re
import subprocess
import uuid
from typing import Any
from urllib.parse import urlencode, urljoin

_SDK_VERSION = "1.0.0"


def _resolve_hermes_version() -> str:
    """Resolve the running Hermes version at plugin load time.

    Strategy:
    1. Import ``hermes_cli.__version__`` directly (same process, zero cost).
    2. Fall back to ``hermes --version`` subprocess and parse the output.
    3. Return ``"unknown"`` if both approaches fail.
    """
    # --- strategy 1: in-process import ---
    try:
        from hermes_cli import __version__  # type: ignore[import]
        if __version__:
            return __version__
    except Exception:  # noqa: BLE001
        pass

    # --- strategy 2: subprocess ---
    try:
        result = subprocess.run(
            ["hermes", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        # Expected first line: "Hermes Agent v0.9.0 (2026.4.13)"
        match = re.search(r"Hermes Agent v(\d+\.\d+\.\d+)", result.stdout)
        if match:
            return match.group(1)
    except Exception:  # noqa: BLE001
        pass

    return "unknown"


_AGENT_RUNTIME = f"hermes@{_resolve_hermes_version()}"

# Headers to strip when logging or forwarding requests
_SENSITIVE_HEADER_KEYS = frozenset(
    {
        "authorization",
        "x-api-key",
        "api-key",
        "cookie",
        "set-cookie",
        "x-auth-token",
        "x-access-token",
        "proxy-authorization",
    }
)


def build_url(base: str, path: str, params: dict[str, Any] | None = None) -> str:
    """Build a full URL from base address, path and optional query params.

    Examples:
        build_url("https://example.com", "/v1/check")
            -> "https://example.com/v1/check"
        build_url("https://example.com/api", "/v1/check", {"foo": "bar"})
            -> "https://example.com/api/v1/check?foo=bar"
    """
    # Ensure the base ends with "/" so urljoin doesn't drop path segments
    if not base.endswith("/"):
        base = base + "/"
    # Strip leading slash from path to avoid urljoin treating it as absolute
    path = path.lstrip("/")
    url = urljoin(base, path)
    if params:
        url = f"{url}?{urlencode({k: v for k, v in params.items() if v is not None})}"
    return url


def generate_request_id() -> str:
    """Return a UUID4 string suitable for the X-Request-Id header."""
    return str(uuid.uuid4())


def get_sdk_headers(access_token: str | None = None) -> dict[str, str]:
    """Return standard HTTP headers for APS requests.

    Args:
        access_token: Bearer token for the Authorization header.
                      Omitted when None.

    Returns:
        Dict of header name -> value.
    """
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "X-Request-Id": generate_request_id(),
        "X-SDK-Version": _SDK_VERSION,
        "X-Agent-Runtime": _AGENT_RUNTIME,
    }
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    return headers


def filter_sensitive_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of *headers* with sensitive keys removed.

    Comparison is case-insensitive.  Removed keys:
        authorization, x-api-key, api-key, cookie, set-cookie,
        x-auth-token, x-access-token, proxy-authorization
    """
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in _SENSITIVE_HEADER_KEYS
    }
