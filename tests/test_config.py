"""Unit tests for environment-driven settings targeting the MAP Realtime API."""

import pytest

from yrobot.config import (
    DEFAULT_MAP_MODEL,
    DEFAULT_PERSONA,
    DEFAULT_REALTIME_URL,
    MAP_HOSTS,
    PROACTIVE_POLICY,
    RETIRED_DEMO_HOSTS,
    TRAINED_SYSTEM_LINE,
    Settings,
    normalize_url,
)


def test_defaults_target_official_map_api():
    s = Settings()
    assert (
        s.url
        == "wss://api.modelbest.cn/v1/realtime?mode=video&model=MiniCPM-o-4.5-Realtime"
    )
    assert s.url == DEFAULT_REALTIME_URL
    assert s.chunk_ms == 1000
    assert s.send_video is True
    assert s.realtime_mode == "video"
    assert s.proactive_enabled is True
    assert s.system_prompt.startswith(TRAINED_SYSTEM_LINE + "\n")
    assert len(s.effective_system_prompt) > len(s.system_prompt)


def test_application_env_defaults_target_official_map_api(monkeypatch):
    monkeypatch.delenv("YROBOT_REALTIME_URL", raising=False)
    monkeypatch.delenv("YROBOT_REALTIME_MODE", raising=False)
    assert Settings.from_env().url == DEFAULT_REALTIME_URL


def test_from_env_accepts_an_explicit_mapping():
    settings = Settings.from_env(
        {
            "YROBOT_REALTIME_URL": "api.modelbest.ai",
            "YROBOT_REALTIME_MODE": "audio",
            "MAP_API_KEY": "sk-test",
            "YROBOT_PERSONA": "Be concise.",
        }
    )
    assert (
        settings.url
        == "wss://api.modelbest.ai/v1/realtime?mode=audio&model=MiniCPM-o-4.5-Realtime"
    )
    assert settings.send_video is False
    assert settings.proactive_enabled is False
    assert settings.api_key == "sk-test"
    assert settings.system_prompt.endswith("Be concise.")


@pytest.mark.parametrize("url", ["https://example.com", "file:///tmp/socket", "wss:///missing"])
def test_realtime_url_requires_a_websocket_host(url):
    with pytest.raises(ValueError, match="ws://|host"):
        normalize_url(url)


@pytest.mark.parametrize("host", sorted(RETIRED_DEMO_HOSTS))
def test_retired_demo_hosts_are_rejected(host):
    with pytest.raises(ValueError, match="retired demo host"):
        normalize_url(host)
    with pytest.raises(ValueError, match="retired demo host"):
        Settings.from_env({"YROBOT_REALTIME_URL": f"wss://{host}/v1/realtime?mode=video"})


def test_realtime_mode_selects_audio_without_url(monkeypatch):
    monkeypatch.delenv("YROBOT_REALTIME_URL", raising=False)
    monkeypatch.setenv("YROBOT_REALTIME_MODE", "audio")
    s = Settings.from_env()
    assert s.url == DEFAULT_REALTIME_URL.replace("mode=video", "mode=audio")
    assert s.send_video is False
    assert s.proactive_enabled is False
    assert s.session_budget_s == 550.0


def test_from_env_overrides(monkeypatch):
    monkeypatch.setenv("YROBOT_REALTIME_URL", "api.modelbest.ai")
    monkeypatch.setenv("YROBOT_REALTIME_MODE", "audio")
    monkeypatch.setenv("MAP_API_KEY", "map-key-123")
    monkeypatch.setenv("YROBOT_TLS_VERIFY", "0")
    monkeypatch.setenv("YROBOT_CHUNK_MS", "1000")
    monkeypatch.setenv("YROBOT_PERSONA", "只说中文。")
    monkeypatch.setenv("YROBOT_BARGE_ECHO_SIMILARITY", "0.8")
    monkeypatch.setenv("YROBOT_BARGE_UNEXPLAINED_DB", "-44")
    monkeypatch.setenv("YROBOT_BARGE_CONFIRM_MS", "600")
    s = Settings.from_env()
    assert s.url == "wss://api.modelbest.ai/v1/realtime?mode=audio&model=MiniCPM-o-4.5-Realtime"
    assert s.api_key == "map-key-123"
    assert s.tls_verify is False
    assert s.send_video is False
    assert s.barge_echo_similarity == 0.8
    assert s.barge_unexplained_db == -44.0
    assert s.barge_confirm_ms == 600
    assert s.system_prompt == f"{TRAINED_SYSTEM_LINE}\n只说中文。"


def test_empty_persona_keeps_trained_line_only(monkeypatch):
    monkeypatch.setenv("YROBOT_PERSONA", "  ")
    monkeypatch.setenv("YROBOT_PROACTIVE", "false")
    assert Settings.from_env().system_prompt == TRAINED_SYSTEM_LINE


def test_explicit_audio_url_sets_derived_flags(monkeypatch):
    monkeypatch.setenv(
        "YROBOT_REALTIME_URL",
        "wss://api.modelbest.cn/v1/realtime?mode=audio&model=MiniCPM-o-4.5-Realtime",
    )
    settings = Settings.from_env()
    assert settings.realtime_mode == "audio"
    assert settings.send_video is False
    assert settings.proactive_enabled is False
    assert settings.session_budget_s == 550.0


@pytest.mark.parametrize("chunk_ms", [20, 500, 2000])
def test_chunk_size_must_match_model_inference_unit(chunk_ms):
    with pytest.raises(ValueError, match="must be 1000"):
        Settings(chunk_ms=chunk_ms)


@pytest.mark.parametrize("similarity", [-0.1, 1.1])
def test_echo_similarity_must_be_normalized(similarity):
    with pytest.raises(ValueError, match="between 0 and 1"):
        Settings(barge_echo_similarity=similarity)


@pytest.mark.parametrize("unexplained_db", [-121.0, 0.1])
def test_unexplained_energy_threshold_must_be_decibels(unexplained_db):
    with pytest.raises(ValueError, match="between -120 and 0"):
        Settings(barge_unexplained_db=unexplained_db)


@pytest.mark.parametrize("confirm_ms", [199, 2001])
def test_barge_confirmation_window_is_bounded(confirm_ms):
    with pytest.raises(ValueError, match="between 200 and 2000"):
        Settings(barge_confirm_ms=confirm_ms)


@pytest.mark.parametrize("confirm_ms", [59, 501])
def test_fast_barge_confirmation_must_precede_safe_path(confirm_ms):
    with pytest.raises(ValueError, match="FAST_CONFIRM"):
        Settings(barge_fast_confirm_ms=confirm_ms, barge_confirm_ms=500)


def test_map_hosts_and_model_normalization():
    assert MAP_HOSTS == frozenset({"api.modelbest.cn", "api.modelbest.ai"})
    assert DEFAULT_MAP_MODEL == "MiniCPM-o-4.5-Realtime"

    assert (
        normalize_url("api.modelbest.cn")
        == f"wss://api.modelbest.cn/v1/realtime?mode=video&model={DEFAULT_MAP_MODEL}"
    )
    assert (
        normalize_url("wss://api.modelbest.ai/v1/realtime", mode="audio")
        == f"wss://api.modelbest.ai/v1/realtime?mode=audio&model={DEFAULT_MAP_MODEL}"
    )
    assert (
        normalize_url("wss://api.modelbest.cn/v1/realtime?model=Custom-Model")
        == "wss://api.modelbest.cn/v1/realtime?mode=video&model=Custom-Model"
    )
    assert (
        normalize_url("wss://api.modelbest.cn/v1/realtime?model=Custom-Model", model="Override")
        == "wss://api.modelbest.cn/v1/realtime?mode=video&model=Override"
    )
    assert (
        normalize_url("ws://localhost:8006")
        == f"ws://localhost:8006/v1/realtime?mode=video&model={DEFAULT_MAP_MODEL}"
    )


def test_default_persona_is_single_line():
    assert "\n" not in DEFAULT_PERSONA
    assert "Reachy" in DEFAULT_PERSONA


def test_env_loads_map_api_key_model_and_emotions_library():
    s1 = Settings.from_env(
        {
            "YROBOT_REALTIME_URL": "api.modelbest.cn",
            "MAP_API_KEY": "  map-secret  ",
            "YROBOT_MODEL": "  MiniCPM-o-Custom  ",
            "YROBOT_EMOTIONS_LIBRARY": "  pollen-robotics/reachy-mini-emotions-library  ",
        }
    )
    assert s1.api_key == "map-secret"
    assert s1.model == "MiniCPM-o-Custom"
    assert s1.url == "wss://api.modelbest.cn/v1/realtime?mode=video&model=MiniCPM-o-Custom"
    assert s1.emotions_library == "pollen-robotics/reachy-mini-emotions-library"

    s2 = Settings.from_env(
        {
            "MAP_API_KEY": "   ",
            "YROBOT_MODEL": " ",
            "YROBOT_EMOTIONS_LIBRARY": "",
        }
    )
    assert s2.api_key is None
    assert s2.model is None
    assert s2.emotions_library is None


@pytest.mark.parametrize("vad", [-1, 4, True])
def test_vad_aggressiveness_must_be_valid_webrtc_mode(vad):
    with pytest.raises(ValueError, match="VAD_AGGRESSIVENESS"):
        Settings(vad_aggressiveness=vad)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"session_budget_s": 0.0}, "SESSION_BUDGET_S"),
        ({"session_budget_s": -5.0}, "SESSION_BUDGET_S"),
        ({"kv_budget_tokens": 0.0}, "KV_BUDGET"),
        ({"kv_budget_tokens": -1.0}, "KV_BUDGET"),
        ({"reconnect_delay_s": -0.1}, "RECONNECT_DELAY_S"),
        ({"head_tracking_weight": -0.1}, "HEAD_TRACKING_WEIGHT"),
    ],
)
def test_numeric_budget_and_weight_bounds(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Settings(**kwargs)


def test_effective_system_prompt_requires_video_and_no_duplication():
    audio = Settings(
        url="wss://api.modelbest.cn/v1/realtime?mode=audio&model=MiniCPM-o-4.5-Realtime",
        proactive_enabled=True,
    )
    assert audio.send_video is False
    assert PROACTIVE_POLICY not in audio.effective_system_prompt

    already = Settings(
        system_prompt=f"{TRAINED_SYSTEM_LINE}\n{PROACTIVE_POLICY}",
        proactive_enabled=True,
    )
    assert already.effective_system_prompt.count(PROACTIVE_POLICY) == 1
