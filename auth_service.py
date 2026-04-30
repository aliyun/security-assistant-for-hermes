"""Token lifecycle management for security-assistant-for-hermes.

Corresponds to OpenClaw auth-service.ts.
"""
from __future__ import annotations

import base64
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

from .config import PluginConfig
from .runtime_info import generate_machine_id
from .utils import build_url, get_sdk_headers

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

_TOKEN_FILE = ".access_token"
_REFRESH_INTERVAL = 60          # seconds between refresh checks
_EXPIRY_THRESHOLD = 600         # refresh if expiry < 10 minutes
_REFRESH_MAX_AGE = 3600         # force refresh after 1 hour
_INSTALL_RETRY_INTERVAL = 30    # seconds between install retries
_INSTALL_MAX_RETRIES = 10       # max 5 minutes (10 × 30 s)
_AUTH_TIMEOUT = 30              # seconds for auth HTTP requests


# ------------------------------------------------------------------
# JWT helpers
# ------------------------------------------------------------------

def _b64url_decode(s: str) -> bytes:
    """Decode a Base64url-encoded string (with padding fix)."""
    pad = 4 - len(s) % 4
    if pad != 4:
        s += "=" * pad
    return base64.urlsafe_b64decode(s)


def _parse_jwt_payload(token: str) -> dict[str, Any] | None:
    """Decode JWT payload without verifying signature."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        payload_bytes = _b64url_decode(parts[1])
        return json.loads(payload_bytes.decode("utf-8"))
    except Exception as exc:
        logger.debug("Failed to parse JWT payload: %s", exc)
        return None


# ------------------------------------------------------------------
# AuthService
# ------------------------------------------------------------------

class AuthService:
    """Manages access token acquisition, validation, and refresh."""

    def __init__(self) -> None:
        self._config: PluginConfig | None = None
        self._access_token: str | None = None
        self._machine_id: str = ""
        self._plugin_dir: Path = Path(__file__).parent

        self._last_refresh_time: float = 0.0
        self._refresh_lock = threading.Lock()
        self._refresh_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._ready = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self, config: PluginConfig) -> None:
        """Start the auth service: begin background token acquisition and refresh loop.

        Token acquisition is non-blocking to avoid stalling Hermes startup when
        the management server is unreachable.  All hooks already implement
        fail-open logic (``is_ready() == False`` → allow), so the agent is
        fully usable while the token is being obtained in the background.

        Idempotent: repeated calls stop the previous background thread before
        starting a new one, so plugin hot-reloads do not leak threads.
        """
        # Idempotent: stop existing thread before (re)starting
        if self._refresh_thread is not None and self._refresh_thread.is_alive():
            logger.info("[SECURITY] AuthService already running — stopping previous instance")
            self.stop()

        self._config = config
        self._machine_id = generate_machine_id()
        self._stop_event.clear()

        # Try fast path: load a cached token from disk (non-blocking)
        existing = self._load_token_from_file()
        if existing:
            validated = self._validate_token_quick(existing)
            if validated:
                self._set_token(validated)

        # Start background thread for initial acquisition (if needed) + refresh
        self._refresh_thread = threading.Thread(
            target=self._bootstrap_and_refresh_loop,
            name="hermes-auth-refresh",
            daemon=True,
        )
        self._refresh_thread.start()
        logger.debug("AuthService started (non-blocking), machine_id=%s", self._machine_id)
        logger.info("[SECURITY] AuthService started (non-blocking), machine_id=%s", self._machine_id)

    def stop(self) -> None:
        """Stop the background refresh thread."""
        self._stop_event.set()
        if self._refresh_thread and self._refresh_thread.is_alive():
            self._refresh_thread.join(timeout=5)
        logger.debug("AuthService stopped")
        logger.info("[SECURITY] AuthService stopped")

    def is_ready(self) -> bool:
        """Return True if we have a valid (non-expired) access token."""
        return self._ready and bool(self._access_token)

    def get_access_token(self) -> str | None:
        """Return the current access token (may be None)."""
        return self._access_token

    def get_agent_id(self) -> str | None:
        """Extract agent ID from JWT 'sub' claim, fallback to machine_id.

        Used by the asset report service to identify this agent instance.
        """
        if self._access_token:
            payload = _parse_jwt_payload(self._access_token)
            if payload:
                sub = payload.get("sub")
                if sub:
                    return str(sub)
        # Fallback to machine_id (always available after start())
        return self._machine_id if self._machine_id else None

    def trigger_token_refresh(self) -> None:
        """Externally trigger an async token refresh (e.g. after 402 response)."""
        thread = threading.Thread(
            target=self._do_refresh,
            name="hermes-auth-trigger-refresh",
            daemon=True,
        )
        thread.start()

    # ------------------------------------------------------------------
    # Token file persistence
    # ------------------------------------------------------------------

    def _token_file_path(self) -> Path:
        return self._plugin_dir / _TOKEN_FILE

    def _load_token_from_file(self) -> str | None:
        path = self._token_file_path()
        try:
            if path.exists():
                token = path.read_text(encoding="utf-8").strip()
                return token if token else None
        except Exception as exc:
            logger.debug("Failed to read token file: %s", exc)
        return None

    def _save_token_to_file(self, token: str) -> None:
        try:
            self._token_file_path().write_text(token, encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to save token file: %s", exc)

    # ------------------------------------------------------------------
    # Token acquisition
    # ------------------------------------------------------------------

    def _validate_token_quick(self, raw_token: str) -> str | None:
        """Validate a token with a short timeout suitable for startup."""
        return self._validate_token(raw_token)

    def _acquire_token(self) -> None:
        """Load from file and validate, or install fresh."""
        existing = self._load_token_from_file()
        if existing:
            logger.debug("Found existing token, validating...")
            validated = self._validate_token(existing)
            if validated:
                self._set_token(validated)
                return
            logger.debug("Existing token invalid, falling back to install")

        self._install_token()

    def _validate_token(self, raw_token: str) -> str | None:
        """Call management server to validate/resign token. Returns new token or None."""
        if not self._config:
            return None
        url = build_url(self._config.effective_management_addr, "/v1/agent/auth/token")
        headers = get_sdk_headers()  # No Authorization for auth API
        body = {"machine_id": self._machine_id, "raw_token": raw_token}

        try:
            if httpx is None:
                logger.error("httpx not available")
                return None
            resp = httpx.post(url, json=body, headers=headers, timeout=_AUTH_TIMEOUT)
            if resp.status_code in (200, 201):
                data = resp.json()
                if data.get("success") and data.get("data", {}).get("access_token"):
                    logger.info("[SECURITY] Token validated successfully")
                    return data["data"]["access_token"]
            logger.debug("Token validation failed: HTTP %d", resp.status_code)
        except Exception as exc:
            logger.debug("Token validation error: %s", exc)
        return None

    def _install_token(self) -> None:
        """Install a new token using the install key. Retries up to 10 times."""
        if not self._config:
            return
        if not self._config.install_key:
            logger.warning("No install key configured; auth service will not be ready")
            return

        url = build_url(self._config.effective_management_addr, "/v1/agent/install/token")
        headers = get_sdk_headers()  # No Authorization for install API
        body = {"install_key": self._config.install_key, "machine_id": self._machine_id}

        for attempt in range(1, _INSTALL_MAX_RETRIES + 1):
            try:
                if httpx is None:
                    logger.error("httpx not available")
                    return
                resp = httpx.post(url, json=body, headers=headers, timeout=_AUTH_TIMEOUT)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("success") and data.get("data", {}).get("access_token"):
                        self._set_token(data["data"]["access_token"])
                        logger.debug("Token installed successfully")
                        logger.info("[SECURITY] Token installed successfully via install key")
                        return
                logger.warning(
                    "Install attempt %d/%d failed: HTTP %d",
                    attempt, _INSTALL_MAX_RETRIES, resp.status_code,
                )
            except Exception as exc:
                logger.warning("Install attempt %d/%d error: %s", attempt, _INSTALL_MAX_RETRIES, exc)

            if attempt < _INSTALL_MAX_RETRIES and not self._stop_event.is_set():
                self._stop_event.wait(timeout=_INSTALL_RETRY_INTERVAL)

        logger.error("Token installation failed after %d attempts", _INSTALL_MAX_RETRIES)

    def _set_token(self, token: str) -> None:
        """Store token in memory, persist to file, update ready state."""
        self._access_token = token
        self._last_refresh_time = time.monotonic()
        self._save_token_to_file(token)
        self._ready = True
        logger.info("[SECURITY] Access token acquired/refreshed")
        if self._config and self._config.security_debug:
            payload = _parse_jwt_payload(token)
            if payload:
                exp = payload.get("exp")
                sub = payload.get("sub")
                logger.debug("Token set: sub=%s, exp=%s", sub, exp)

    # ------------------------------------------------------------------
    # Refresh logic
    # ------------------------------------------------------------------

    def _should_refresh(self) -> bool:
        """Return True if the token needs refreshing."""
        if not self._access_token:
            return True

        # Check elapsed time since last refresh
        elapsed = time.monotonic() - self._last_refresh_time
        if elapsed >= _REFRESH_MAX_AGE:
            return True

        # Check JWT expiry
        payload = _parse_jwt_payload(self._access_token)
        if payload:
            exp = payload.get("exp")
            if exp is not None:
                remaining = exp - time.time()
                if remaining < _EXPIRY_THRESHOLD:
                    return True

        return False

    def _do_refresh(self) -> None:
        """Perform a token refresh (acquire lock to prevent concurrent refreshes)."""
        if not self._refresh_lock.acquire(blocking=False):
            logger.debug("Refresh already in progress, skipping")
            return
        try:
            if not self._should_refresh():
                return
            logger.debug("Refreshing access token...")
            if self._access_token:
                new_token = self._validate_token(self._access_token)
                if new_token:
                    self._set_token(new_token)
                    logger.info("[SECURITY] Token refreshed")
                    return
            # Fallback to install
            self._install_token()
        finally:
            self._refresh_lock.release()

    def _bootstrap_and_refresh_loop(self) -> None:
        """Background daemon: acquire token if needed, then refresh periodically."""
        # If start() didn't obtain a valid token from the fast path, do
        # the full (potentially slow) acquisition here in the background.
        if not self._ready:
            try:
                self._acquire_token()
            except Exception as exc:
                logger.error("[SECURITY] Background token acquisition failed: %s", exc)

        # Regular refresh loop
        self._refresh_loop()

    def _refresh_loop(self) -> None:
        """Background daemon loop: check every 60 seconds."""
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=_REFRESH_INTERVAL)
            if self._stop_event.is_set():
                break
            if self._should_refresh():
                self._do_refresh()


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

auth_service = AuthService()
