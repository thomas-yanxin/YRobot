"""Unit tests for protocol helpers (no network)."""

import base64
import json
import logging
import threading
import time
import wave

import numpy as np
import pytest

from yrobot.config import Settings, normalize_url
from yrobot.realtime import (
    RealtimeClient,
    ThinkFilter,
    _parse_delta,
    build_session_payload,
    encode_reference_wav,
    prepare_voice_payload,
)


def test_normalize_url_variants():
    video = "wss://api.modelbest.cn/v1/realtime?mode=video&model=MiniCPM-o-4.5-Realtime"
    audio = "wss://api.modelbest.cn/v1/realtime?mode=audio&model=MiniCPM-o-4.5-Realtime"
    assert normalize_url("api.modelbest.cn") == video
    assert normalize_url(video) == video
    assert normalize_url(video, "audio") == audio
    assert (
        normalize_url("ws://localhost:8006")
        == "ws://localhost:8006/v1/realtime?mode=video&model=MiniCPM-o-4.5-Realtime"
    )


def test_parse_audio_delta_roundtrip():
    pcm = np.array([0.0, 0.5, -0.5], dtype="<f4")
    event = {
        "type": "response.output.delta",
        "kind": "audio",
        "audio": base64.b64encode(pcm.tobytes()).decode(),
        "response_id": "resp-1",
        "input_id": "input-1",
        "metrics": {"kv_cache_length": 321},
    }
    delta = _parse_delta(event)
    assert delta.kind == "audio"
    assert np.allclose(delta.audio, pcm)
    assert delta.response_id == "resp-1"
    assert delta.input_id == "input-1"
    assert delta.metrics["kv_cache_length"] == 321


def test_parse_listen_and_text():
    listen = _parse_delta({"kind": "listen"})
    assert (listen.kind, listen.text, len(listen.audio)) == ("listen", "", 0)
    assert _parse_delta({"kind": "text", "text": "hi"}).text == "hi"


def test_send_chunk_carries_input_id_and_exact_model_unit():
    class FakeSocket:
        def __init__(self):
            self.messages = []

        def send(self, raw):
            self.messages.append(json.loads(raw))

    client = RealtimeClient(Settings(), lambda delta: None, lambda reason: None)
    client._ws = FakeSocket()
    client._send_lock = threading.Lock()
    client.send_chunk(
        np.zeros(16_000, np.float32),
        jpeg=None,
        force_listen=True,
        input_id="input-42",
    )
    sent = client._ws.messages[0]
    assert sent["input"]["input_id"] == "input-42"
    assert sent["input"]["force_listen"] is True


def test_send_chunk_rejects_partial_inference_unit():
    client = RealtimeClient(Settings(), lambda delta: None, lambda reason: None)
    with pytest.raises(ValueError, match="16000 samples"):
        client.send_chunk(
            np.zeros(8_000, np.float32),
            jpeg=None,
            force_listen=True,
            input_id="partial",
        )


def test_think_filter_strips_spans_across_deltas():
    f = ThinkFilter()
    assert f.feed("hello <thi") == "hello "
    assert f.feed("nk>secret plan</th") == ""
    assert f.feed("ink> world") == " world"


def test_think_filter_passes_plain_text():
    f = ThinkFilter()
    assert f.feed("你好，") + f.feed("今天天气不错。") == "你好，今天天气不错。"


def test_reference_wav_is_converted_to_float32_16k_mono(tmp_path):
    path = tmp_path / "voice.wav"
    stereo = np.column_stack([np.full(8_000, 8192, np.int16), np.full(8_000, -4096, np.int16)])
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(8_000)
        wav.writeframes(stereo.astype("<i2").tobytes())

    decoded = np.frombuffer(base64.b64decode(encode_reference_wav(str(path))), dtype="<f4")
    assert abs(len(decoded) - 16_000) <= 2
    assert np.allclose(decoded.mean(), 0.0625, atol=1e-3)


def test_reference_wav_downsampling_filters_above_nyquist(tmp_path):
    rate = 48_000
    t = np.arange(rate, dtype=np.float64) / rate
    passband = 0.5 * np.sin(2 * np.pi * 1_000 * t)
    stopband = 0.5 * np.sin(2 * np.pi * 12_000 * t)
    pcm = np.clip((passband + stopband) * 32767.0, -32768, 32767).astype("<i2")

    path = tmp_path / "hi_rate.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())

    decoded = np.frombuffer(base64.b64decode(encode_reference_wav(str(path))), dtype="<f4")
    assert abs(len(decoded) - 16_000) <= 2
    spectrum = np.abs(np.fft.rfft(decoded[100:]))
    freqs = np.fft.rfftfreq(len(decoded[100:]), d=1.0 / 16_000)
    tone_1k = spectrum[np.argmin(np.abs(freqs - 1_000))]
    aliased_4k = spectrum[np.argmin(np.abs(freqs - 4_000))]
    assert aliased_4k < 0.1 * tone_1k


def test_session_payload_includes_proactive_prompt_and_reference_voice(tmp_path):
    path = tmp_path / "voice.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(np.zeros(1_600, dtype="<i2").tobytes())

    payload = build_session_payload(Settings(ref_audio_path=str(path)))

    assert payload["system_prompt"].startswith("You are a helpful assistant.")
    assert "持续观察和倾听" in payload["system_prompt"]
    assert payload["config"] == {"length_penalty": 1.1}
    assert payload["voice"]["ref_audio_base64"]


def test_session_payload_can_disable_proactive_policy():
    payload = build_session_payload(Settings(proactive_enabled=False))
    assert "持续观察和倾听" not in payload["system_prompt"]
    assert "voice" not in payload


def test_prepare_voice_payload_reused_without_rereading_disk(tmp_path):
    path = tmp_path / "voice.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16_000)
        wav.writeframes(np.ones(1_600, dtype="<i2").tobytes())

    settings = Settings(ref_audio_path=str(path))
    voice_payload = prepare_voice_payload(settings)
    assert "ref_audio_base64" in voice_payload
    path.unlink()

    payload = build_session_payload(settings, voice_payload=voice_payload)
    assert payload["voice"] == voice_payload

    empty_payload = build_session_payload(settings, voice_payload={})
    assert "voice" not in empty_payload


class _FakeSocket:
    def __init__(self, events, *, close_on_session_close=True):
        self._events = list(events)
        self.sent = []
        self.closed = False
        self._close_on_session_close = close_on_session_close
        self._cv = threading.Condition()

    def push(self, event):
        with self._cv:
            self._events.append(event)
            self._cv.notify_all()

    def finish(self):
        with self._cv:
            self.closed = True
            self._cv.notify_all()

    def send(self, raw):
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg.get("type") == "session.close" and self._close_on_session_close:
            self.finish()

    def close(self):
        self.finish()

    def __iter__(self):
        while True:
            with self._cv:
                while not self._events and not self.closed:
                    self._cv.wait(timeout=0.05)
                if self._events:
                    item = self._events.pop(0)
                elif self.closed:
                    return
            if isinstance(item, Exception):
                raise item
            yield json.dumps(item)


def test_open_passes_bearer_header_without_logging_secret_and_reuses_voice_payload(
    monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)
    captured = {}
    sock = _FakeSocket([])

    def fake_connect(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        sock.push({"type": "session.queue_done"})

        def reply_created():
            while not any(m.get("type") == "session.init" for m in sock.sent):
                time.sleep(0.005)
            sock.push({"type": "session.created", "session_id": "sess-1"})

        threading.Thread(target=reply_created, daemon=True).start()
        return sock

    monkeypatch.setattr("yrobot.realtime.connect", fake_connect)
    settings = Settings(
        url="wss://api.modelbest.cn/v1/realtime?mode=video&model=MiniCPM-o-4.5-Realtime",
        api_key="super-secret-token",
        ref_audio_path="/nonexistent/does-not-read.wav",
    )
    client = RealtimeClient(
        settings,
        lambda delta: None,
        lambda reason: None,
        voice_payload={"ref_audio_base64": "cached-b64"},
    )
    client.open(timeout=2.0)
    assert client.session_id == "sess-1"
    assert captured["kwargs"]["additional_headers"] == {
        "Authorization": "Bearer super-secret-token"
    }
    init_msg = next(m for m in sock.sent if m["type"] == "session.init")
    assert init_msg["payload"]["voice"] == {"ref_audio_base64": "cached-b64"}
    assert "super-secret-token" not in caplog.text
    client.close()


def test_open_requires_map_api_key_for_official_map_hosts():
    client = RealtimeClient(Settings(api_key=None), lambda delta: None, lambda reason: None)
    with pytest.raises(ValueError, match="MAP_API_KEY is required"):
        client.open(timeout=2.0)


def test_open_without_api_key_allowed_for_local_server(monkeypatch):
    captured = {}
    sock = _FakeSocket(
        [{"type": "session.queue_done"}, {"type": "session.created", "session_id": "s2"}]
    )

    def fake_connect(url, **kwargs):
        captured["kwargs"] = kwargs
        return sock

    monkeypatch.setattr("yrobot.realtime.connect", fake_connect)
    client = RealtimeClient(
        Settings(url="ws://localhost:8006/v1/realtime?mode=video", api_key=None),
        lambda delta: None,
        lambda reason: None,
    )
    client.open(timeout=2.0)
    assert "additional_headers" not in captured["kwargs"]
    client.close()


def test_open_fails_fast_when_gateway_closes_before_ready(monkeypatch):
    sock = _FakeSocket([{"type": "session.closed", "reason": "auth_failed"}])
    monkeypatch.setattr("yrobot.realtime.connect", lambda url, **kwargs: sock)

    closed_reasons = []
    client = RealtimeClient(
        Settings(api_key="test-key"),
        lambda delta: None,
        closed_reasons.append,
    )
    t0 = time.monotonic()
    with pytest.raises(ConnectionError, match="gateway closed before ready: auth_failed"):
        client.open(timeout=30.0)
    assert time.monotonic() - t0 < 1.0
    assert closed_reasons == ["auth_failed"]


def test_open_surfaces_map_error_detail_on_close(monkeypatch):
    sock = _FakeSocket(
        [{"type": "error", "error": {"code": "invalid_api_key", "message": "bad key"}}]
    )
    monkeypatch.setattr("yrobot.realtime.connect", lambda url, **kwargs: sock)

    client = RealtimeClient(
        Settings(api_key="bad-key"),
        lambda delta: None,
        lambda reason: None,
    )
    with pytest.raises(ConnectionError, match="invalid_api_key: bad key"):
        client.open(timeout=5.0)


def test_open_fails_fast_when_gateway_drops_after_queue_done(monkeypatch):
    sock = _FakeSocket([{"type": "session.queue_done"}, ConnectionResetError("eof")])
    monkeypatch.setattr("yrobot.realtime.connect", lambda url, **kwargs: sock)

    client = RealtimeClient(
        Settings(api_key="test-key"),
        lambda delta: None,
        lambda reason: None,
    )
    t0 = time.monotonic()
    with pytest.raises(ConnectionError, match="gateway closed before ready: connection_lost"):
        client.open(timeout=30.0)
    assert time.monotonic() - t0 < 1.0


def test_open_cancels_promptly_on_stop_event(monkeypatch):
    sock = _FakeSocket([])
    monkeypatch.setattr("yrobot.realtime.connect", lambda url, **kwargs: sock)

    stop = threading.Event()
    threading.Timer(0.05, stop.set).start()

    client = RealtimeClient(
        Settings(api_key="test-key"),
        lambda delta: None,
        lambda reason: None,
    )
    t0 = time.monotonic()
    with pytest.raises(InterruptedError, match="session open cancelled"):
        client.open(timeout=30.0, stop_event=stop)
    assert time.monotonic() - t0 < 1.0
    assert any(
        m.get("type") == "session.close" and m.get("reason") == "user_stop" for m in sock.sent
    )
