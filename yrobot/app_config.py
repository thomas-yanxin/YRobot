"""Persistent dashboard settings for the Reachy Mini app.

The daemon environment remains authoritative. Dashboard values are stored in
the robot user's config directory (with ``0o600`` permissions because ``api_key``
is optional here) and fill only variables that the daemon did not provide.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI, HTTPException

from yrobot.config import DEFAULT_PERSONA, Settings, normalize_url

logger = logging.getLogger(__name__)

CONFIG_PATH_ENV = "YROBOT_CONFIG_PATH"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "yrobot" / "settings.json"

FIELD_TO_ENV = {
    "gateway_url": "YROBOT_REALTIME_URL",
    "tls_verify": "YROBOT_TLS_VERIFY",
    "video_enabled": "YROBOT_REALTIME_MODE",
    "proactive_enabled": "YROBOT_PROACTIVE",
    "persona": "YROBOT_PERSONA",
}
REQUIRED_FIELDS = frozenset(FIELD_TO_ENV)
OPTIONAL_FIELDS = frozenset({"api_key"})
ALLOWED_FIELDS = REQUIRED_FIELDS | OPTIONAL_FIELDS


def _require_bool(document: Mapping[str, Any], name: str) -> bool:
    value = document.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def validate_document(
    document: Mapping[str, Any],
    *,
    existing_api_key: str | None = None,
) -> dict[str, str | bool]:
    """Normalize one settings form into its persisted representation."""
    keys = set(document)
    missing = sorted(REQUIRED_FIELDS - keys)
    unknown = sorted(keys - ALLOWED_FIELDS)
    if missing or unknown:
        detail = []
        if missing:
            detail.append(f"missing: {', '.join(missing)}")
        if unknown:
            detail.append(f"unknown: {', '.join(unknown)}")
        raise ValueError("invalid settings fields (" + "; ".join(detail) + ")")

    raw_url = document.get("gateway_url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError("gateway_url must be a non-empty string")
    video = _require_bool(document, "video_enabled")
    tls_verify = _require_bool(document, "tls_verify")
    proactive = _require_bool(document, "proactive_enabled")

    persona = document.get("persona")
    if not isinstance(persona, str):
        raise ValueError("persona must be a string")
    persona = persona.strip()
    if "\n" in persona or "\r" in persona:
        raise ValueError("persona must be a single line")
    if len(persona) > 240:
        raise ValueError("persona must be at most 240 characters")

    raw_key = document.get("api_key")
    if raw_key is not None and not isinstance(raw_key, str):
        raise ValueError("api_key must be a string")
    api_key = raw_key.strip() if isinstance(raw_key, str) and raw_key.strip() else existing_api_key

    url = normalize_url(raw_url.strip(), mode="video" if video else "audio")
    settings_env = {
        "YROBOT_REALTIME_URL": url,
        "YROBOT_TLS_VERIFY": "1" if tls_verify else "0",
        "YROBOT_PROACTIVE": "1" if proactive and video else "0",
        "YROBOT_PERSONA": persona,
    }
    if api_key:
        settings_env["MAP_API_KEY"] = api_key
    Settings.from_env(settings_env)

    persisted: dict[str, str | bool] = {
        "gateway_url": url,
        "tls_verify": tls_verify,
        "video_enabled": video,
        "proactive_enabled": proactive and video,
        "persona": persona,
    }
    if api_key:
        persisted["api_key"] = api_key
    return persisted


class AppConfig:
    """Read and atomically persist dashboard-editable YRobot settings."""

    def __init__(self, path: Path | None = None) -> None:
        configured = os.environ.get(CONFIG_PATH_ENV)
        self.path = Path(configured).expanduser() if path is None and configured else path
        if self.path is None:
            self.path = DEFAULT_CONFIG_PATH

    def load(self) -> dict[str, str | bool]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("settings root must be an object")
            return validate_document(raw)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("ignoring invalid settings file %s: %s", self.path, exc)
            return {}

    @staticmethod
    def as_environment(document: Mapping[str, str | bool]) -> dict[str, str]:
        if not document:
            return {}
        env = {
            "YROBOT_REALTIME_URL": str(document["gateway_url"]),
            "YROBOT_TLS_VERIFY": "1" if document["tls_verify"] else "0",
            "YROBOT_PROACTIVE": "1" if document["proactive_enabled"] else "0",
            "YROBOT_PERSONA": str(document["persona"]),
        }
        api_key = document.get("api_key")
        if isinstance(api_key, str) and api_key.strip():
            env["MAP_API_KEY"] = api_key.strip()
        return env

    def effective_environment(self, environ: Mapping[str, str]) -> dict[str, str]:
        """Merge persisted values below the daemon/process environment."""
        merged = self.as_environment(self.load())
        merged.update(environ)
        return merged

    def view(self, environ: Mapping[str, str]) -> dict[str, Any]:
        effective = self.effective_environment(environ)
        settings = Settings.from_env(effective)
        persona = effective.get("YROBOT_PERSONA", DEFAULT_PERSONA).strip()
        overrides = [field for field, env_name in FIELD_TO_ENV.items() if env_name in environ]
        if (
            "video_enabled" not in overrides
            and "YROBOT_REALTIME_URL" in environ
            and "mode" in parse_qs(urlsplit(environ["YROBOT_REALTIME_URL"]).query)
        ):
            overrides.append("video_enabled")
        if "MAP_API_KEY" in environ:
            overrides.append("api_key")
        return {
            "gateway_url": settings.url,
            "api_key_configured": bool(settings.api_key),
            "tls_verify": settings.tls_verify,
            "video_enabled": settings.send_video,
            "proactive_enabled": settings.proactive_enabled,
            "persona": persona,
            "environment_overrides": overrides,
            "config_path": str(self.path),
        }

    def save(self, document: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
        existing = self.load().get("api_key")
        existing_key = existing if isinstance(existing, str) else None
        normalized = validate_document(document, existing_api_key=existing_key)
        merged = self.as_environment(normalized)
        merged.update(environ)
        Settings.from_env(merged)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
            delete=False,
        ) as handle:
            json.dump(normalized, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            temporary = Path(handle.name)
        temporary.chmod(0o600)
        temporary.replace(self.path)
        return self.view(environ)


def register_settings_routes(
    app: FastAPI,
    store: AppConfig,
    get_environment: Callable[[], Mapping[str, str]] = lambda: os.environ,
) -> None:
    """Attach the small settings API consumed by ``yrobot/static``."""

    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return {"settings": store.view(get_environment())}

    @app.put("/api/settings")
    def put_settings(document: dict[str, Any]) -> dict[str, Any]:
        try:
            settings = store.save(document, get_environment())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "settings": settings,
            "restart_required": True,
            "message": "Settings saved. Restart YRobot to apply them.",
        }
