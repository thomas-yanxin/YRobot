"""Runtime configuration.

All tunables live in one frozen dataclass built from ``YROBOT_*`` and
``MAP_API_KEY`` environment variables (a ``.env`` file is honoured), so no
other module reads the environment. Defaults target the official ModelBest MAP
MiniCPM-o-4.5-Realtime API
(https://platform.modelbest.cn/console/models/MiniCPM-o-4.5-Realtime).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import parse_qs, urlsplit, urlunsplit

# The duplex template was trained with this exact first line; keep persona and
# proactive policy short so the model remains in its realtime distribution.
TRAINED_SYSTEM_LINE = "You are a helpful assistant."
DEFAULT_PERSONA = (
    "你是 Reachy，一个友好有活力的桌面机器人，能自然点头、摇头和用身体表达情绪，"
    "用对方的语言简短口语化地回复。"
)
PROACTIVE_POLICY = (
    "持续观察和倾听；只在出现明确、重要的新变化时主动简短提醒，不解说静态场景，"
    "不抢用户的话，非紧急主动发言保持克制。"
)

# Official ModelBest MAP Realtime API:
# https://platform.modelbest.cn/console/models/MiniCPM-o-4.5-Realtime
DEFAULT_MAP_HOST = "api.modelbest.cn"
MAP_HOSTS = frozenset({"api.modelbest.cn", "api.modelbest.ai"})
RETIRED_DEMO_HOSTS = frozenset({"minicpmo45.modelbest.cn", "minicpmo45-test.modelbest.cn"})
DEFAULT_MAP_MODEL = "MiniCPM-o-4.5-Realtime"
DEFAULT_REALTIME_URL = (
    f"wss://{DEFAULT_MAP_HOST}/v1/realtime?mode=video&model={DEFAULT_MAP_MODEL}"
)


def build_system_prompt(persona: str) -> str:
    parts = [TRAINED_SYSTEM_LINE]
    if persona.strip():
        parts.append(persona.strip())
    return "\n".join(parts)


def normalize_url(raw: str, mode: str | None = None, model: str | None = None) -> str:
    """Normalize a bare host, host:port or ws(s) URL to the MAP realtime endpoint.

    An explicit mode in ``raw`` is preserved unless ``mode`` is supplied.
    Video is the product default; audio remains an explicit low-bandwidth mode.
    Retired demo hosts are rejected explicitly.
    """
    if "://" not in raw:
        raw = f"wss://{raw}"
    parts = urlsplit(raw)
    if parts.scheme not in {"ws", "wss"}:
        raise ValueError("YRobot realtime URL must use ws:// or wss://")
    if not parts.netloc:
        raise ValueError("YRobot realtime URL must include a host")
    if parts.hostname in RETIRED_DEMO_HOSTS:
        raise ValueError(
            f"retired demo host {parts.hostname!r} no longer serves realtime inference; "
            f"use {DEFAULT_REALTIME_URL} (or api.modelbest.ai) with MAP_API_KEY"
        )
    path = parts.path if parts.path not in ("", "/") else "/v1/realtime"
    query = {k: v[0] for k, v in parse_qs(parts.query).items()}
    selected_mode = mode or query.get("mode", "video")
    if selected_mode not in {"audio", "video"}:
        raise ValueError("YRobot realtime mode must be 'audio' or 'video'")
    query["mode"] = selected_mode
    selected_model = (
        model.strip() if model is not None and model.strip() else query.get("model", "")
    )
    query["model"] = selected_model or DEFAULT_MAP_MODEL
    qs = "&".join(f"{k}={v}" for k, v in sorted(query.items()))
    return urlunsplit((parts.scheme, parts.netloc, path, qs, ""))


def _opt_str(name: str, environ: Mapping[str, str]) -> str | None:
    raw = environ.get(name)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def _flag(name: str, default: bool, environ: Mapping[str, str]) -> bool:
    raw = environ.get(name)
    return default if raw is None else raw.strip().lower() in ("1", "true", "yes", "on")


def _num(name: str, default: float, environ: Mapping[str, str]) -> float:
    raw = environ.get(name)
    return default if raw is None else float(raw)


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    url: str = DEFAULT_REALTIME_URL
    tls_verify: bool = True
    system_prompt: str = build_system_prompt(DEFAULT_PERSONA)
    length_penalty: float = 1.1

    # MiniCPM-o 4.5 advances its duplex timeline in fixed one-second audio
    # units. Sub-second input.append calls can return a synthetic listen
    # without applying force_listen because no inference logits were produced.
    chunk_ms: int = 1000

    frame_period_active_s: float = 1.0
    frame_period_idle_s: float = 3.0
    scene_change_threshold: float = 0.04

    # Session rotation: video defaults below its 300 s public cap; audio mode
    # selects 550 s below its 600 s cap. KV pressure can rotate either sooner.
    session_budget_s: float = 280.0
    kv_budget_tokens: float = 7200.0
    reconnect_delay_s: float = 2.5

    vad_aggressiveness: int = 2
    # A candidate is treated as self-echo only when it both matches recent
    # playout and leaves less than this much unexplained near-end energy.
    barge_echo_similarity: float = 0.75
    barge_unexplained_db: float = -42.0
    # Head bumps are loud but brief. Do not destroy playback until unexplained
    # near-end evidence spans this long (including the initial 200 ms window).
    barge_confirm_ms: int = 500
    barge_fast_confirm_ms: int = 140
    barge_hard_confirm_ms: int = 360
    barge_fast_echo_similarity: float = 0.45
    barge_fast_unexplained_db: float = -36.0
    force_listen_count: int | None = None
    head_tracking_weight: float = 0.4
    ref_audio_path: str | None = None
    tts_ref_audio_path: str | None = None
    proactive_enabled: bool = True
    api_key: str | None = None
    model: str | None = None
    emotions_library: str | None = None

    def __post_init__(self) -> None:
        if self.chunk_ms != 1000:
            raise ValueError("YROBOT_CHUNK_MS must be 1000 for MiniCPM-o 4.5 duplex")
        if self.realtime_mode not in {"audio", "video"}:
            raise ValueError("YRobot realtime mode must be 'audio' or 'video'")
        if isinstance(self.vad_aggressiveness, bool) or self.vad_aggressiveness not in (0, 1, 2, 3):
            raise ValueError("YROBOT_VAD_AGGRESSIVENESS must be 0, 1, 2, or 3")
        if self.session_budget_s <= 0:
            raise ValueError("YROBOT_SESSION_BUDGET_S must be positive")
        if self.kv_budget_tokens <= 0:
            raise ValueError("YROBOT_KV_BUDGET must be positive")
        if self.reconnect_delay_s < 0:
            raise ValueError("YROBOT_RECONNECT_DELAY_S must be non-negative")
        if self.head_tracking_weight < 0:
            raise ValueError("YROBOT_HEAD_TRACKING_WEIGHT must be non-negative")
        if not 0.0 <= self.barge_echo_similarity <= 1.0:
            raise ValueError("YROBOT_BARGE_ECHO_SIMILARITY must be between 0 and 1")
        if not -120.0 <= self.barge_unexplained_db <= 0.0:
            raise ValueError("YROBOT_BARGE_UNEXPLAINED_DB must be between -120 and 0")
        if not 200 <= self.barge_confirm_ms <= 2000:
            raise ValueError("YROBOT_BARGE_CONFIRM_MS must be between 200 and 2000")
        if not (
            60
            <= self.barge_fast_confirm_ms
            <= self.barge_hard_confirm_ms
            <= self.barge_confirm_ms
        ):
            raise ValueError(
                "YROBOT_BARGE_FAST_CONFIRM_MS <= YROBOT_BARGE_HARD_CONFIRM_MS <= BARGE_CONFIRM_MS"
            )
        if self.force_listen_count is not None and self.force_listen_count < 0:
            raise ValueError("YROBOT_FORCE_LISTEN_COUNT must be non-negative")
        if not 0.0 <= self.barge_fast_echo_similarity <= 1.0:
            raise ValueError("YROBOT_BARGE_FAST_ECHO_SIMILARITY must be between 0 and 1")
        if not -120.0 <= self.barge_fast_unexplained_db <= 0.0:
            raise ValueError("YROBOT_BARGE_FAST_UNEXPLAINED_DB must be between -120 and 0")
        if self.frame_period_active_s <= 0 or self.frame_period_idle_s <= 0:
            raise ValueError("YRobot camera periods must be positive")
        if not 0.0 <= self.scene_change_threshold <= 1.0:
            raise ValueError("YROBOT_SCENE_CHANGE_THRESHOLD must be between 0 and 1")

    @property
    def realtime_mode(self) -> str:
        """Realtime mode selected in ``url`` (``video`` or ``audio``)."""
        return parse_qs(urlsplit(self.url).query).get("mode", ["video"])[0]

    @property
    def send_video(self) -> bool:
        """Whether camera frames should be transmitted (derived from ``realtime_mode``)."""
        return self.realtime_mode == "video"

    @property
    def effective_system_prompt(self) -> str:
        """Prompt sent to the model after applying the proactive policy."""
        if (
            not self.proactive_enabled
            or not self.send_video
            or PROACTIVE_POLICY in self.system_prompt
        ):
            return self.system_prompt
        return f"{self.system_prompt}\n{PROACTIVE_POLICY}"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Build settings from a supplied mapping or the process environment."""
        env = os.environ if environ is None else environ
        persona = env.get("YROBOT_PERSONA", DEFAULT_PERSONA).strip()
        raw_url = env.get("YROBOT_REALTIME_URL") or DEFAULT_REALTIME_URL
        requested_mode = _opt_str("YROBOT_REALTIME_MODE", env)
        if requested_mode is not None:
            requested_mode = requested_mode.lower()
        model = _opt_str("YROBOT_MODEL", env)
        url = normalize_url(raw_url, requested_mode, model=model)
        actual_mode = parse_qs(urlsplit(url).query).get("mode", ["video"])[0]
        proactive = (actual_mode == "video") and _flag("YROBOT_PROACTIVE", True, env)
        default_session_budget = 280.0 if actual_mode == "video" else 550.0
        return cls(
            url=url,
            tls_verify=_flag("YROBOT_TLS_VERIFY", True, env),
            system_prompt=build_system_prompt(persona),
            length_penalty=_num("YROBOT_LENGTH_PENALTY", 1.1, env),
            chunk_ms=int(_num("YROBOT_CHUNK_MS", 1000, env)),
            frame_period_active_s=_num("YROBOT_FRAME_CAPTURE_PERIOD_S", 1.0, env),
            frame_period_idle_s=_num("YROBOT_FRAME_IDLE_HEARTBEAT_S", 3.0, env),
            scene_change_threshold=_num("YROBOT_SCENE_CHANGE_THRESHOLD", 0.04, env),
            session_budget_s=_num("YROBOT_SESSION_BUDGET_S", default_session_budget, env),
            kv_budget_tokens=_num("YROBOT_KV_BUDGET", 7200.0, env),
            reconnect_delay_s=_num("YROBOT_RECONNECT_DELAY_S", 2.5, env),
            vad_aggressiveness=int(_num("YROBOT_VAD_AGGRESSIVENESS", 2, env)),
            barge_echo_similarity=_num("YROBOT_BARGE_ECHO_SIMILARITY", 0.75, env),
            barge_unexplained_db=_num("YROBOT_BARGE_UNEXPLAINED_DB", -42.0, env),
            barge_confirm_ms=int(_num("YROBOT_BARGE_CONFIRM_MS", 500, env)),
            barge_fast_confirm_ms=int(_num("YROBOT_BARGE_FAST_CONFIRM_MS", 140, env)),
            barge_hard_confirm_ms=int(_num("YROBOT_BARGE_HARD_CONFIRM_MS", 360, env)),
            barge_fast_echo_similarity=_num("YROBOT_BARGE_FAST_ECHO_SIMILARITY", 0.45, env),
            barge_fast_unexplained_db=_num("YROBOT_BARGE_FAST_UNEXPLAINED_DB", -36.0, env),
            force_listen_count=(
                None
                if _opt_str("YROBOT_FORCE_LISTEN_COUNT", env) is None
                else int(_num("YROBOT_FORCE_LISTEN_COUNT", 0, env))
            ),
            head_tracking_weight=_num("YROBOT_HEAD_TRACKING_WEIGHT", 0.4, env),
            ref_audio_path=_opt_str("YROBOT_REF_AUDIO_PATH", env),
            tts_ref_audio_path=_opt_str("YROBOT_TTS_REF_AUDIO_PATH", env),
            proactive_enabled=proactive,
            api_key=_opt_str("MAP_API_KEY", env),
            model=model,
            emotions_library=_opt_str("YROBOT_EMOTIONS_LIBRARY", env),
        )
