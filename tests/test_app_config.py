"""Dashboard configuration persistence and API tests."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from yrobot.app_config import AppConfig, register_settings_routes, validate_document


def _document(**overrides):
    document = {
        "gateway_url": "api.modelbest.cn",
        "tls_verify": True,
        "video_enabled": True,
        "proactive_enabled": True,
        "persona": "你是一个简洁、友好的桌面机器人。",
    }
    document.update(overrides)
    return document


def test_validate_document_normalizes_mode_and_disables_proactive_in_audio():
    document = validate_document(_document(video_enabled=False))
    assert (
        document["gateway_url"]
        == "wss://api.modelbest.cn/v1/realtime?mode=audio&model=MiniCPM-o-4.5-Realtime"
    )
    assert document["proactive_enabled"] is False


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"persona": "line one\nline two"}, "single line"),
        ({"persona": "x" * 241}, "240"),
        ({"gateway_url": "https://example.com"}, "ws://"),
        ({"gateway_url": "minicpmo45.modelbest.cn"}, "retired demo host"),
    ],
)
def test_validate_document_rejects_unsafe_values(override, message):
    with pytest.raises(ValueError, match=message):
        validate_document(_document(**override))


def test_store_round_trip_and_environment_precedence(tmp_path):
    path = tmp_path / "config" / "settings.json"
    store = AppConfig(path)

    saved = store.save(_document(api_key="sk-secret"), {})
    assert saved["video_enabled"] is True
    assert saved["api_key_configured"] is True
    assert "api_key" not in saved
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text(encoding="utf-8"))["persona"].startswith("你是")

    effective = store.view({"YROBOT_PERSONA": "Managed persona.", "MAP_API_KEY": "env-key"})
    assert effective["persona"] == "Managed persona."
    assert effective["api_key_configured"] is True
    assert "persona" in effective["environment_overrides"]
    assert "api_key" in effective["environment_overrides"]


def test_store_preserves_existing_api_key_when_blank_on_save(tmp_path):
    path = tmp_path / "settings.json"
    store = AppConfig(path)

    store.save(_document(api_key="stored-secret"), {})
    updated = store.save(_document(api_key="", persona="新的性格"), {})
    assert updated["api_key_configured"] is True
    assert store.effective_environment({})["MAP_API_KEY"] == "stored-secret"


def test_invalid_persisted_file_falls_back_to_defaults(tmp_path, caplog):
    path = tmp_path / "settings.json"
    path.write_text("not-json", encoding="utf-8")
    view = AppConfig(path).view({})
    assert view["video_enabled"] is True
    assert view["api_key_configured"] is False
    assert "ignoring invalid settings file" in caplog.text


def test_settings_api_saves_and_never_leaks_api_key(tmp_path):
    store = AppConfig(tmp_path / "settings.json")
    app = FastAPI()
    register_settings_routes(app, store, get_environment=lambda: {})
    client = TestClient(app)

    initial = client.get("/api/settings")
    assert initial.status_code == 200
    assert initial.json()["settings"]["api_key_configured"] is False

    response = client.put(
        "/api/settings",
        json=_document(video_enabled=False, api_key="secret-map-key"),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["restart_required"] is True
    assert body["settings"]["video_enabled"] is False
    assert body["settings"]["api_key_configured"] is True
    assert "secret-map-key" not in response.text


def test_settings_api_rejects_unknown_fields(tmp_path):
    store = AppConfig(tmp_path / "settings.json")
    app = FastAPI()
    register_settings_routes(app, store, get_environment=lambda: {})
    client = TestClient(app)

    response = client.put("/api/settings", json={**_document(), "token": "nope"})
    assert response.status_code == 422
    assert "unknown: token" in response.json()["detail"]


@pytest.mark.parametrize(
    ("daemon_env", "expected_override"),
    [
        (
            {"YROBOT_REALTIME_URL": "wss://api.modelbest.cn/v1/realtime?mode=audio"},
            "video_enabled",
        ),
        ({"YROBOT_REALTIME_MODE": "audio"}, "video_enabled"),
    ],
)
def test_daemon_audio_mode_overrides_persisted_video_cleanly(
    tmp_path, daemon_env, expected_override
):
    store = AppConfig(tmp_path / "settings.json")
    store.save(_document(video_enabled=True, proactive_enabled=True), {})

    app = FastAPI()
    register_settings_routes(app, store, get_environment=lambda: daemon_env)
    client = TestClient(app)

    get_resp = client.get("/api/settings")
    assert get_resp.status_code == 200
    assert get_resp.json()["settings"]["video_enabled"] is False
    assert get_resp.json()["settings"]["proactive_enabled"] is False
    assert expected_override in get_resp.json()["settings"]["environment_overrides"]

    put_resp = client.put(
        "/api/settings", json=_document(video_enabled=True, proactive_enabled=True)
    )
    assert put_resp.status_code == 200
    payload = put_resp.json()["settings"]
    assert payload["video_enabled"] is False
    assert payload["proactive_enabled"] is False
    assert "mode=audio" in payload["gateway_url"]
