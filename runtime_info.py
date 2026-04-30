"""Machine ID generation and system information collection.

Uses only Python standard library — zero third-party dependencies.
"""
from __future__ import annotations

import hashlib
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any


# ------------------------------------------------------------------
# Machine ID
# ------------------------------------------------------------------

def _get_raw_machine_id() -> str:
    """Get platform-native machine ID."""
    system = platform.system()

    if system == "Darwin":  # macOS
        try:
            result = subprocess.run(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            for line in result.stdout.splitlines():
                if "IOPlatformUUID" in line:
                    return line.split('"')[-2]
        except Exception:
            pass

    elif system == "Linux":
        for path in ["/var/lib/dbus/machine-id", "/etc/machine-id"]:
            try:
                return Path(path).read_text().strip()
            except (FileNotFoundError, PermissionError):
                continue

    # Fallback: hostname-based deterministic ID
    return socket.gethostname()


def generate_machine_id(instance_identifier: str = "") -> str:
    """Generate unique machine ID with hermes-agent prefix.

    Format: mid_{sha256("hermes-agent:{raw_id}:{instance_identifier}")}
    """
    raw_id = _get_raw_machine_id()
    combined = f"hermes-agent:{raw_id}"
    if instance_identifier:
        combined = f"{combined}:{instance_identifier}"
    hash_hex = hashlib.sha256(combined.encode()).hexdigest()
    return f"mid_{hash_hex}"


# ------------------------------------------------------------------
# System Information
# ------------------------------------------------------------------

def _get_local_ip() -> str:
    """Get local network IP address via UDP socket trick."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(2)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return ""


def _normalize_arch() -> str:
    """Return normalized CPU architecture string."""
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        return "arm64"
    if machine in ("x86_64", "amd64"):
        return "x64"
    return machine


def _get_platform() -> str:
    system = platform.system()
    mapping = {"Darwin": "darwin", "Linux": "linux", "Windows": "windows"}
    return mapping.get(system, system.lower())


def collect_system_info() -> dict[str, Any]:
    """Gather basic system information.

    Returns a dict with keys:
        platform   - darwin / linux / windows
        arch       - arm64 / x64 / ...
        os_version - human-readable OS version string
        hostname   - network hostname
    """
    return {
        "platform": _get_platform(),
        "arch": _normalize_arch(),
        "os_version": platform.version(),
        "hostname": socket.gethostname(),
        "ip": _get_local_ip(),
    }
