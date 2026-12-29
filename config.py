"""Validated application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


@dataclass(frozen=True)
class Settings:
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8765
    mt5_dir: str | None = None
    mt5_mql5_root: str | None = None
    allow_network_dashboard: bool = False
    log_level: str = "INFO"


def load_settings() -> Settings:
    host = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost"} and not _env_bool(
        "ALLOW_NETWORK_DASHBOARD", False
    ):
        raise ValueError(
            "Non-loopback DASHBOARD_HOST requires ALLOW_NETWORK_DASHBOARD=true"
        )
    port = _env_int("DASHBOARD_PORT", 8765)
    if not 1024 <= port <= 65535:
        raise ValueError("DASHBOARD_PORT must be between 1024 and 65535")
    return Settings(
        dashboard_host=host,
        dashboard_port=port,
        mt5_dir=os.environ.get("MT5_DIR") or None,
        mt5_mql5_root=os.environ.get("MT5_MQL5_ROOT") or None,
        allow_network_dashboard=_env_bool("ALLOW_NETWORK_DASHBOARD", False),
        log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    )
