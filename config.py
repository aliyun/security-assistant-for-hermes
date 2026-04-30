"""Configuration loader for security-assistant-for-hermes plugin.

Priority: environment variables > plugin config.yaml > defaults
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PLUGIN_DIR = Path(__file__).parent

# ------------------------------------------------------------------
# Defaults
# ------------------------------------------------------------------
_DEFAULTS: dict[str, Any] = {
    "ENDPOINT_ADDR": "https://cn-shanghai.agent-security.aliyuncs.com",
    "PROTECT_SERVER_ADDR": "",
    "MANAGEMENT_SERVER_ADDR": "",
    "INSTALL_KEY": "",
    "SECURITY_DEBUG": False,
    "CHECK_TIMEOUT": 2,
}


def _load_yaml_config() -> dict[str, Any]:
    """Load config.yaml from the plugin directory (best-effort, no third-party deps)."""
    config_path = _PLUGIN_DIR / "config.yaml"
    if not config_path.exists():
        return {}
    result: dict[str, Any] = {}
    try:
        # Minimal YAML key: value parser (handles simple flat mappings only)
        for line in config_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                key, _, val = line.partition(":")
                key = key.strip()
                val = val.strip()
                # Strip inline comments
                if " #" in val:
                    val = val[: val.index(" #")].strip()
                # Type coercion
                if val.lower() in ("true", "yes"):
                    result[key] = True
                elif val.lower() in ("false", "no"):
                    result[key] = False
                elif val.isdigit():
                    result[key] = int(val)
                elif val:
                    result[key] = val
    except Exception:
        pass
    return result


def _coerce(key: str, value: str) -> Any:
    """Coerce an env-var string to the expected type based on the default."""
    default = _DEFAULTS.get(key)
    if isinstance(default, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(default, int):
        try:
            return int(value)
        except ValueError:
            return default
    return value


@dataclass
class PluginConfig:
    # Unified endpoint; individual server addresses override this
    endpoint_addr: str = field(default_factory=lambda: _DEFAULTS["ENDPOINT_ADDR"])
    protect_server_addr: str = field(default_factory=lambda: _DEFAULTS["PROTECT_SERVER_ADDR"])
    management_server_addr: str = field(default_factory=lambda: _DEFAULTS["MANAGEMENT_SERVER_ADDR"])

    install_key: str = field(default_factory=lambda: _DEFAULTS["INSTALL_KEY"])
    security_debug: bool = field(default_factory=lambda: _DEFAULTS["SECURITY_DEBUG"])
    check_timeout: int = field(default_factory=lambda: _DEFAULTS["CHECK_TIMEOUT"])

    @property
    def effective_protect_addr(self) -> str:
        return self.protect_server_addr or self.endpoint_addr

    @property
    def effective_management_addr(self) -> str:
        return self.management_server_addr or self.endpoint_addr


def load_config() -> PluginConfig:
    """Build PluginConfig respecting priority: env > config.yaml > defaults."""
    yaml_cfg = _load_yaml_config()

    def get(key: str) -> Any:
        env_val = os.environ.get(key)
        if env_val is not None:
            return _coerce(key, env_val)
        if key in yaml_cfg:
            return yaml_cfg[key]
        return _DEFAULTS[key]

    return PluginConfig(
        endpoint_addr=get("ENDPOINT_ADDR"),
        protect_server_addr=get("PROTECT_SERVER_ADDR"),
        management_server_addr=get("MANAGEMENT_SERVER_ADDR"),
        install_key=get("INSTALL_KEY"),
        security_debug=get("SECURITY_DEBUG"),
        check_timeout=get("CHECK_TIMEOUT"),
    )


# Module-level singleton — callers: `from .config import config`
config = load_config()
