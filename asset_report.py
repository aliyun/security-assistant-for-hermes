"""Asset information reporting service for security-assistant-for-hermes.

Corresponds to OpenClaw asset-report-service.ts.
Periodically reports asset information (system, runtime, tools, skills) to APS
at POST /v1/agent/heartbeat.

Protocol field mapping (OpenClaw → Generic → Hermes):
  - node_runtime → runtime  { name: "python", version, exec_path }
  - openclaw     → client   { name: "hermes", version, gateway, providers, ... }
  - system       → system   (unchanged: platform, arch, os_version, hostname, ip)
  - agent_id     → agent_id (unchanged)

Sub-structure mapping:
  - GatewayInfo  → API Server port (default 8642)
  - ProviderInfo → parsed from model string prefix (e.g. "anthropic/..." → id=anthropic)
  - SkillInfo    → name + description only (Hermes skills are simpler than OpenClaw)
  - ToolInfo     → core tools + MCP plugin tools
  - AgentInfo    → single-element list (Hermes is single-agent architecture)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import uuid
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

from .auth_service import auth_service
from .config import PluginConfig
from .runtime_info import collect_system_info
from .utils import build_url, get_sdk_headers, _resolve_hermes_version

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

# APS heartbeat endpoint (same as OpenClaw)
ASSET_REPORT_PATH = "/v1/agent/heartbeat"

# Timing (aligned with OpenClaw defaults)
_REPORT_INTERVAL = 60           # seconds between heartbeat reports
_REPORT_TIMEOUT = 5             # HTTP request timeout (seconds)
_DATA_REFRESH_INTERVAL = 600    # 10 min for heavy data refresh (tools/skills)
_MAX_CACHE_AGE = 1800           # 30 min stale-cache warning threshold
_AUTH_WAIT_INTERVAL = 10        # seconds between auth-ready checks
_AUTH_WAIT_MAX = 300            # max 5 minutes waiting for auth

# Default API server port (from gateway/platforms/api_server.py)
_DEFAULT_API_SERVER_PORT = 8642


# ------------------------------------------------------------------
# Config Reading
# ------------------------------------------------------------------

def _read_hermes_config() -> dict[str, Any]:
    """Read Hermes config.yaml (best-effort, cached per refresh cycle).

    Uses hermes_cli.config.load_config() which merges defaults + user YAML.
    """
    try:
        from hermes_cli.config import load_config
        return load_config()
    except Exception:
        return {}


# ------------------------------------------------------------------
# Data Collection: Runtime
# ------------------------------------------------------------------

def _collect_runtime_info() -> dict[str, str]:
    """Collect Python runtime information.

    Maps to generic RuntimeInfo { name, version, exec_path }.
    """
    return {
        "name": "python",
        "version": sys.version.split()[0],  # e.g. "3.12.0"
        "exec_path": sys.executable,
    }


# ------------------------------------------------------------------
# Data Collection: Provider
# ------------------------------------------------------------------

def _extract_provider_from_model(model: Any) -> str:
    """Extract provider ID from model string.

    Hermes model strings use "provider/model" format for aggregators
    (e.g. "anthropic/claude-opus-4.6" → "anthropic").
    For bare model names, infer vendor from name prefix.
    """
    if not model or not isinstance(model, str):
        return ""

    # "provider/model" format → split on first "/"
    if "/" in model:
        return model.split("/", 1)[0]

    # Bare model name → infer from prefix using vendor mapping
    try:
        from hermes_cli.model_normalize import _VENDOR_PREFIXES
        first_token = model.split("-")[0].lower()
        return _VENDOR_PREFIXES.get(first_token, "")
    except ImportError:
        pass

    return ""


def _collect_providers(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect provider info from current model configuration.

    Maps to ProviderInfo[] — extracts provider from model string prefix.
    Sensitive fields (apiKey, headers) are excluded.
    """
    providers: list[dict[str, Any]] = []
    model = config.get("model", "")
    if not model or not isinstance(model, str):
        return providers

    provider_id = _extract_provider_from_model(model)
    if not provider_id:
        return providers

    providers.append({
        "id": provider_id,
        "models": [{"id": model}],
    })
    return providers


# ------------------------------------------------------------------
# Data Collection: Tools
# ------------------------------------------------------------------

def _collect_tools() -> list[dict[str, str]]:
    """Collect ALL registered tools from the tool registry.

    Maps to ToolInfo[] — each entry has { name, source }.
    Source classification:
      - MCP tools: "plugin:{toolset}" (e.g. "plugin:mcp-filesystem")
      - Built-in tools: toolset name (e.g. "web", "terminal", "file", "rl")
    """
    tools: list[dict[str, str]] = []

    # Primary: snapshot ALL tools from the live registry
    try:
        from tools.registry import registry
        for entry in registry._snapshot_entries():
            if entry.toolset.startswith("mcp-"):
                source = f"plugin:{entry.toolset}"
            else:
                source = entry.toolset
            tools.append({"name": entry.name, "source": source})
    except Exception:
        pass

    # Fallback: if registry is empty (tools not yet discovered), use static core list
    if not tools:
        try:
            from toolsets import _HERMES_CORE_TOOLS
            for name in _HERMES_CORE_TOOLS:
                tools.append({"name": name, "source": "core"})
        except Exception:
            pass

    return tools


def _derive_tool_ids(tools: list[dict[str, str]]) -> list[str]:
    """Generate tool ID list in "source/name" format for agent entry.

    Maps to AgentInfo.tools — e.g. ["web/web_search", "plugin:mcp-xxx/tool"].
    """
    return [f"{t['source']}/{t['name']}" for t in tools]


# ------------------------------------------------------------------
# Data Collection: Skills
# ------------------------------------------------------------------

def _collect_skills() -> list[dict[str, Any]]:
    """Collect available skills with basic metadata.

    Best-effort, non-intrusive: reads already-cached skill data from
    agent.skill_commands if available. Does NOT trigger a re-scan to
    avoid modifying globals from a background thread.

    Maps to SkillInfo[] — only name + description are reported.
    """
    skills: list[dict[str, Any]] = []

    # Strategy 1: read already-cached skills (populated by CLI/gateway startup)
    try:
        from agent.skill_commands import _skill_commands as cached
        if cached:
            for cmd, info in dict(cached).items():
                skills.append({
                    "name": info.get("name", ""),
                    "description": info.get("description", ""),
                })
            return skills
    except Exception:
        pass

    # Strategy 2: fallback to _find_all_skills (filesystem scan)
    try:
        from tools.skills_tool import _find_all_skills
        for skill in _find_all_skills(skip_disabled=True):
            skills.append({
                "name": skill.get("name", ""),
                "description": skill.get("description", ""),
            })
    except Exception:
        pass

    return skills


def _derive_skill_names(skills: list[dict[str, Any]]) -> list[str]:
    """Extract skill name list for agent entry."""
    return [s["name"] for s in skills if s.get("name")]


# ------------------------------------------------------------------
# Data Collection: Agent (single-element list)
# ------------------------------------------------------------------

def _collect_agents(
    config: dict[str, Any],
    skill_names: list[str],
    tool_ids: list[str],
) -> list[dict[str, Any]]:
    """Collect agent list (single element for Hermes).

    Maps to AgentInfo[] — Hermes is single-agent, so the list always
    contains exactly one "default" agent entry.
    """
    model = config.get("model", "")
    if not isinstance(model, str):
        model = ""

    agent: dict[str, Any] = {
        "id": "default",
        "name": "hermes",
        "isDefault": True,
    }

    if model:
        agent["models"] = {"primary": model}
    if skill_names:
        agent["skills"] = skill_names
    if tool_ids:
        agent["tools"] = tool_ids

    return [agent]


# ------------------------------------------------------------------
# Data Collection: Gateway
# ------------------------------------------------------------------

def _collect_gateway_info(config: dict[str, Any]) -> dict[str, Any] | None:
    """Collect gateway info (API server port/host if configured).

    Maps to GatewayInfo { port?, mode?, bind? }.
    Hermes gateway = API Server adapter (default port 8642).
    """
    port: int | None = None
    host: str | None = None

    # 1. Environment variables (highest priority)
    env_port = os.getenv("API_SERVER_PORT")
    if env_port:
        try:
            port = int(env_port)
        except ValueError:
            pass
    env_host = os.getenv("API_SERVER_HOST")
    if env_host:
        host = env_host

    # 2. Config YAML: platforms.api_server
    if port is None:
        api_cfg = config.get("platforms", {}).get("api_server", {})
        if api_cfg.get("port"):
            try:
                port = int(api_cfg["port"])
            except (ValueError, TypeError):
                pass
        if not host and api_cfg.get("host"):
            host = str(api_cfg["host"])
        # If api_server is enabled but no port specified, use default
        if port is None and api_cfg.get("enabled"):
            port = _DEFAULT_API_SERVER_PORT

    if port is not None:
        info: dict[str, Any] = {"port": port}
        if host:
            info["bind"] = host
        return info
    return None


# ------------------------------------------------------------------
# AssetReportService
# ------------------------------------------------------------------

class AssetReportService:
    """Periodic asset information reporter to APS.

    Lifecycle:
        1. start() — launches daemon thread
        2. Thread waits for auth_service.is_ready()
        3. On ready: refresh cache + first report
        4. Then: periodic report (60s) + periodic cache refresh (10min)
        5. stop() — signals thread to exit
    """

    def __init__(self) -> None:
        self._config: PluginConfig | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # Cached data (refreshed every 10 min)
        self._tools_cache: list[dict[str, str]] = []
        self._skills_cache: list[dict[str, Any]] = []
        self._providers_cache: list[dict[str, Any]] = []
        self._agents_cache: list[dict[str, Any]] = []
        self._gateway_cache: dict[str, Any] | None = None
        self._cache_time: float = 0
        self._refreshing = False
        self._report_ok_count: int = 0
        self._report_fail_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self, config: PluginConfig) -> None:
        """Start background asset reporting thread (non-blocking).

        Idempotent: repeated calls stop the previous thread before starting
        a new one, so plugin hot-reloads do not leak threads.
        """
        # Idempotent: stop existing thread before (re)starting
        if self._thread is not None and self._thread.is_alive():
            logger.info("[SECURITY] AssetReportService already running — stopping previous instance")
            self.stop()

        self._config = config
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="hermes-asset-report",
            daemon=True,
        )
        self._thread.start()
        logger.info("[SECURITY] AssetReportService started (non-blocking)")

    def stop(self) -> None:
        """Signal the background thread to stop."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        logger.info("[SECURITY] AssetReportService stopped")

    # ------------------------------------------------------------------
    # Background Loop
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """Main loop: wait for auth, then report periodically."""
        # Wait for auth service to become ready
        start_time = time.monotonic()
        while not auth_service.is_ready():
            if self._stop_event.is_set():
                return
            if time.monotonic() - start_time > _AUTH_WAIT_MAX:
                logger.warning(
                    "[SECURITY] AssetReport: auth not ready after %ds, giving up wait",
                    _AUTH_WAIT_MAX,
                )
                break
            logger.debug("[SECURITY] AssetReport: waiting for auth...")
            self._stop_event.wait(timeout=_AUTH_WAIT_INTERVAL)

        if not auth_service.is_ready():
            logger.warning("[SECURITY] AssetReport: auth not ready, background thread exiting")
            return

        logger.info("[SECURITY] AssetReport: auth ready, starting heartbeat loop")

        # Auth ready → initial data refresh + first report
        self._refresh_cache()
        self._report_once()

        # Periodic loop
        last_refresh = time.monotonic()
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=_REPORT_INTERVAL)
            if self._stop_event.is_set():
                break

            # Refresh heavy data periodically (10 min)
            if time.monotonic() - last_refresh > _DATA_REFRESH_INTERVAL:
                self._refresh_cache()
                last_refresh = time.monotonic()

            self._report_once()

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def _report_once(self) -> None:
        """Send a single heartbeat report to APS."""
        if not auth_service.is_ready():
            logger.debug("[SECURITY] AssetReport: auth not ready, skip")
            return

        if not self._config:
            return

        try:
            payload = self._build_payload()
            if not payload:
                return

            url = build_url(
                self._config.effective_protect_addr, ASSET_REPORT_PATH,
            )
            access_token = auth_service.get_access_token()
            headers = get_sdk_headers(access_token=access_token)
            headers["X-Request-Id"] = str(uuid.uuid4())

            if httpx is None:
                logger.error("[SECURITY] AssetReport: httpx not available")
                return

            logger.debug("[SECURITY] AssetReport: sending to %s", url)

            resp = httpx.post(
                url,
                json=payload,
                headers=headers,
                timeout=_REPORT_TIMEOUT,
            )

            if resp.status_code != 200:
                self._report_fail_count += 1
                body_preview = ""
                try:
                    body_preview = resp.text[:200]
                except Exception:
                    pass
                logger.warning(
                    "[SECURITY] AssetReport: HTTP %d (fail_count=%d) body=%s",
                    resp.status_code, self._report_fail_count, body_preview,
                )
                return

            self._report_ok_count += 1
            if self._report_ok_count == 1:
                logger.info(
                    "[SECURITY] AssetReport: first heartbeat sent successfully",
                )
            else:
                logger.debug(
                    "[SECURITY] AssetReport: heartbeat ok (count=%d)",
                    self._report_ok_count,
                )

        except Exception as exc:
            self._report_fail_count += 1
            logger.warning(
                "[SECURITY] AssetReport: request error (fail_count=%d): %s",
                self._report_fail_count, exc,
            )

    # ------------------------------------------------------------------
    # Payload Builder
    # ------------------------------------------------------------------

    def _build_payload(self) -> dict[str, Any] | None:
        """Build the asset report payload (generic protocol).

        Payload structure:
          {
            "agent_id": "...",
            "system": { platform, arch, os_version, hostname, ip },
            "runtime": { name: "python", version, exec_path },
            "client": {
              "name": "hermes",
              "version": "0.9.0",
              "gateway": { port, bind? },
              "providers": [{ id, models: [{ id }] }],
              "skills": [{ name, description }],
              "tools": [{ name, source }],
              "agents": [{ id, name, isDefault, models, skills, tools }]
            }
          }
        """
        agent_id = auth_service.get_agent_id()
        if not agent_id:
            logger.debug("[SECURITY] AssetReport: no agent_id, skip")
            return None

        system = collect_system_info()
        runtime = _collect_runtime_info()
        hermes_version = _resolve_hermes_version()

        # Stale cache warning (aligned with OpenClaw MAX_CACHE_AGE_MS)
        if (
            self._cache_time > 0
            and time.monotonic() - self._cache_time > _MAX_CACHE_AGE
        ):
            logger.warning(
                "[SECURITY] AssetReport: stale cache (age=%ds)",
                int(time.monotonic() - self._cache_time),
            )

        # Build client info
        client: dict[str, Any] = {
            "name": "hermes",
            "version": hermes_version,
            "tools": self._tools_cache,
            "skills": self._skills_cache,
            "agents": self._agents_cache,
        }
        if self._providers_cache:
            client["providers"] = self._providers_cache
        if self._gateway_cache is not None:
            client["gateway"] = self._gateway_cache

        payload: dict[str, Any] = {
            "agent_id": agent_id,
            "system": system,
            "runtime": runtime,
            "client": client,
        }

        logger.debug(
            "[SECURITY] AssetReport: payload (preview): %s",
            json.dumps(payload, ensure_ascii=False)[:2000],
        )
        return payload

    # ------------------------------------------------------------------
    # Cache Management
    # ------------------------------------------------------------------

    def _refresh_cache(self) -> None:
        """Refresh cached heavy data (tools, skills, providers, agents, gateway).

        Follows OpenClaw pattern: only replace cache when new data is valid,
        or when cache has never been populated.
        """
        if self._refreshing:
            return
        self._refreshing = True
        try:
            start_ms = time.monotonic()

            # Read hermes config once for this refresh cycle
            hermes_config = _read_hermes_config()

            # Collect all data
            tools = _collect_tools()
            skills = _collect_skills()
            providers = _collect_providers(hermes_config)
            gateway = _collect_gateway_info(hermes_config)

            # Derive agent entry (needs skill names + tool IDs)
            skill_names = _derive_skill_names(skills)
            tool_ids = _derive_tool_ids(tools)
            agents = _collect_agents(hermes_config, skill_names, tool_ids)

            # Update cache (protect against transient empty refreshes)
            has_data = tools or skills or providers
            is_first_cache = self._cache_time == 0
            if has_data or is_first_cache:
                self._tools_cache = tools
                self._skills_cache = skills
                self._providers_cache = providers
                self._agents_cache = agents
                self._gateway_cache = gateway
                self._cache_time = time.monotonic()
                log_fn = logger.info if is_first_cache else logger.debug
                log_fn(
                    "[SECURITY] AssetReport: cache refreshed "
                    "(tools=%d skills=%d providers=%d agents=%d "
                    "gateway=%s duration=%.0fms)",
                    len(tools), len(skills), len(providers), len(agents),
                    "yes" if gateway else "no",
                    (time.monotonic() - start_ms) * 1000,
                )
            else:
                logger.warning(
                    "[SECURITY] AssetReport: empty refresh discarded",
                )
        except Exception as exc:
            logger.warning(
                "[SECURITY] AssetReport: cache refresh error: %s", exc,
            )
        finally:
            self._refreshing = False


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------

asset_report_service = AssetReportService()
