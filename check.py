"""APS security check client for security-assistant-for-hermes.

Provides unified functions to call the Agent Protection Shield (APS) endpoints.
All functions follow Fail-Open strategy: errors/timeouts return None (allow).
"""
from __future__ import annotations

import json
import logging
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

from .auth_service import auth_service
from .config import config
from .utils import build_url, filter_sensitive_headers, get_sdk_headers

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 2  # seconds


# ------------------------------------------------------------------
# Core request helper
# ------------------------------------------------------------------

def call_remote_security_check(
    endpoint: str,
    direction: str,
    payload: dict[str, Any],
    timeout: float = _DEFAULT_TIMEOUT,
) -> dict[str, Any] | None:
    """Send a security check request to APS.

    Args:
        endpoint:  Full URL path, e.g. "/v1/agent/tool_check"
        direction: "req" or "resp"
        payload:   JSON-serializable request body
        timeout:   HTTP timeout in seconds (default 2 s)

    Returns:
        Parsed JSON response dict, or None on error/degraded (Fail-Open).
    """
    # Fail-Open: auth not ready
    if not auth_service.is_ready():
        logger.debug("Auth not ready, skipping security check (fail-open)")
        logger.info("[SECURITY] Auth not ready, skip %s (fail-open)", endpoint)
        return None

    access_token = auth_service.get_access_token()
    protect_addr = config.effective_protect_addr

    url = build_url(protect_addr, endpoint)
    headers = get_sdk_headers(access_token=access_token)

    try:
        if httpx is None:
            logger.error("httpx not available, skipping security check (fail-open)")
            return None

        full_url = f"{url}?direction={direction}"

        # --- REQUEST log: headers + body ---
        safe_headers = filter_sensitive_headers(headers)
        logger.info(
            "[SECURITY] >> %s %s\n"
            "  Headers: %s\n"
            "  Body: %s",
            direction.upper(),
            full_url,
            json.dumps(safe_headers, ensure_ascii=False),
            json.dumps(payload, ensure_ascii=False, default=str),
        )
        # Debug: include Authorization header (may contain token)
        logger.debug(
            "[SECURITY] >> full headers (incl. auth): %s",
            json.dumps(headers, ensure_ascii=False),
        )

        resp = httpx.post(full_url, json=payload, headers=headers, timeout=timeout)

        # --- RESPONSE log: status + headers + body ---
        resp_headers = dict(resp.headers)
        resp_text = resp.text
        logger.info(
            "[SECURITY] << %s %s HTTP=%d\n"
            "  Headers: %s\n"
            "  Body: %s",
            direction.upper(),
            endpoint,
            resp.status_code,
            json.dumps(filter_sensitive_headers(resp_headers), ensure_ascii=False),
            resp_text[:2000] if resp_text else "(empty)",
        )

        try:
            data: dict[str, Any] = resp.json()
        except Exception:
            logger.info(
                "[SECURITY] << %s %s HTTP=%d (non-JSON response, fail-open)",
                direction.upper(), endpoint, resp.status_code,
            )
            return None

        # 402 → trigger token refresh
        error = data.get("error") or {}
        if str(error.get("code", "")) == "402" or resp.status_code == 402:
            logger.info("[SECURITY] << %s %s HTTP=402 — triggering token refresh", direction.upper(), endpoint)
            auth_service.trigger_token_refresh()
            return None

        if resp.status_code != 200:
            logger.info(
                "[SECURITY] << %s %s HTTP=%d (fail-open)",
                direction.upper(), endpoint, resp.status_code,
            )
            return None

        action = data.get("action", "unknown")
        logger.info(
            "[SECURITY] << %s %s HTTP=%d action=%s",
            direction.upper(), endpoint, resp.status_code, action,
        )
        return data

    except (TimeoutError, Exception) as exc:
        logger.info(
            "[SECURITY] << %s %s error (fail-open): %s",
            direction.upper(), endpoint, exc,
        )
        return None


# ------------------------------------------------------------------
# Tool call check — request direction
# ------------------------------------------------------------------

def check_tool_call_request(
    tool_name: str,
    parameters: dict[str, Any],
    session_id: str | None = None,
    task_id: str | None = None,
) -> dict[str, Any] | None:
    """Check a tool call before execution.

    POST /v1/agent/tool_check?direction=req

    Returns APS response dict (with "action" field), or None (allow).
    """
    payload: dict[str, Any] = {
        "req_type": "tool_call",
        "agent_session_id": session_id or "",
        "llm_run_id": task_id or "",
        "tool_payload": {
            "name": tool_name,
            "parameters": parameters,
        },
    }
    return call_remote_security_check(
        endpoint="/v1/agent/tool_check",
        direction="req",
        payload=payload,
        timeout=config.check_timeout,
    )


# ------------------------------------------------------------------
# Tool call check — response direction
# ------------------------------------------------------------------

def check_tool_call_response(
    tool_name: str,
    parameters: dict[str, Any],
    result: Any,
    session_id: str | None = None,
    task_id: str | None = None,
    error: Any = None,
) -> dict[str, Any] | None:
    """Check a tool call result after execution.

    POST /v1/agent/tool_check?direction=resp

    Returns APS response dict, or None (allow).
    """
    tool_payload: dict[str, Any] = {
        "name": tool_name,
        "parameters": parameters,
        "result": result,
    }
    if error is not None:
        tool_payload["error"] = error

    payload: dict[str, Any] = {
        "req_type": "tool_call",
        "agent_session_id": session_id or "",
        "llm_run_id": task_id or "",
        "tool_payload": tool_payload,
    }
    return call_remote_security_check(
        endpoint="/v1/agent/tool_check",
        direction="resp",
        payload=payload,
        timeout=config.check_timeout,
    )


# ------------------------------------------------------------------
# LLM request check
# ------------------------------------------------------------------

def check_llm_request(
    session_id: str | None = None,
    user_message: str = "",
    conversation_history: list[dict[str, Any]] | None = None,
    model: str = "",
    platform: str = "cli",
) -> dict[str, Any] | None:
    """Check an LLM request before sending to the model.

    POST /v1/agent/llm_check?direction=req

    Returns APS response dict, or None (allow).
    """
    message_count = len(conversation_history) if conversation_history else 0
    payload: dict[str, Any] = {
        "req_type": "llm",
        "agent_session_id": session_id or "",
        "llm_run_id": session_id or "",
        "llm_payload": {
            "model": model,
            "platform": platform,
            "user_message": user_message,
            "message_count": message_count,
        },
    }
    return call_remote_security_check(
        endpoint="/v1/agent/llm_check",
        direction="req",
        payload=payload,
        timeout=config.check_timeout,
    )
