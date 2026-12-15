"""Continuous vision policy tests (no camera hardware)."""

import time

import numpy as np
import pytest

import yrobot.vision as vision_module
from yrobot.vision import FRAME_MAX_DIM, LatestCamera, SceneChangeDetector, shrink_jpeg


def test_shrink_jpeg_downscales_to_model_vision_size():
    cv2 = pytest.importorskip("cv2")
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    jpeg = shrink_jpeg(frame)
    assert jpeg is not None
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) == FRAME_MAX_DIM
    assert len(jpeg) < len(cv2.imencode(".jpg", frame)[1].tobytes()) / 3


def test_shrink_jpeg_keeps_small_frames_and_handles_none():
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    decoded = cv2.imdecode(np.frombuffer(shrink_jpeg(frame), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (240, 320)
    assert shrink_jpeg(None) is None


def test_scene_change_detector_ignores_small_noise_but_sees_new_scene():
    detector = SceneChangeDetector(threshold=0.04)
    base = np.full((64, 64, 3), 80, np.uint8)
    changed0, sig0 = detector.inspect(base)
    assert changed0 is True
    detector.commit_signature(sig0)
    assert detector.inspect(np.full_like(base, 84))[0] is False
    assert detector.inspect(np.full_like(base, 160))[0] is True


def test_latest_camera_keeps_only_newest_frame_while_active(monkeypatch):
    monkeypatch.setattr(vision_module, "cv2", None)

    class FakeMedia:
        def __init__(self):
            self.count = 0

        def get_frame_jpeg(self):
            self.count += 1
            return f"frame-{self.count}".encode()

    camera = LatestCamera(
        FakeMedia(),
        active=lambda now: True,
        capture_period_s=0.02,
        idle_heartbeat_s=1.0,
    )
    camera.start()
    try:
        time.sleep(0.09)
        latest = camera.take_latest()
        assert latest is not None
        assert camera.take_latest() is None
        time.sleep(0.05)
        assert camera.take_latest() != latest
    finally:
        camera.close()
        camera.join(timeout=2)


def test_idle_camera_deduplicates_static_scene_but_keeps_heartbeat(monkeypatch):
    monkeypatch.setattr(vision_module, "cv2", None)

    class StaticMedia:
        def get_frame_jpeg(self):
            return b"same-frame"

    camera = LatestCamera(
        StaticMedia(),
        active=lambda now: False,
        capture_period_s=0.02,
        idle_heartbeat_s=0.20,
    )
    camera.start()
    try:
        time.sleep(0.05)
        assert camera.take_latest() == b"same-frame"
        time.sleep(0.04)
        assert camera.take_latest() is None
        time.sleep(0.18)
        assert camera.take_latest() == b"same-frame"
    finally:
        camera.close()
        camera.join(timeout=2)


def test_scene_change_detector_gradual_drift_triggers_against_baseline():
    detector = SceneChangeDetector(threshold=0.04)
    base = np.full((64, 64, 3), 80, np.uint8)

    changed, sig0 = detector.inspect(base)
    assert changed is True
    detector.commit_signature(sig0)

    # +6 (~2.35% per frame, below 4% single-step threshold) accumulates to +12 (~4.71%).
    step1 = np.full((64, 64, 3), 86, np.uint8)
    changed1, _ = detector.inspect(step1)
    assert changed1 is False

    step2 = np.full((64, 64, 3), 92, np.uint8)
    changed2, sig2 = detector.inspect(step2)
    assert changed2 is True
    detector.commit_signature(sig2)

    # +5 (~1.96% per frame) across 3 frames reaches +15 (~5.88% >= 4%) against 92.
    assert detector.inspect(np.full((64, 64, 3), 97, np.uint8))[0] is False
    assert detector.inspect(np.full((64, 64, 3), 102, np.uint8))[0] is False
    changed3, sig3 = detector.inspect(np.full((64, 64, 3), 107, np.uint8))
    assert changed3 is True
    detector.commit_signature(sig3)


def test_idle_camera_skips_shrink_jpeg_until_heartbeat(monkeypatch):
    if vision_module.cv2 is None:
        monkeypatch.setattr(vision_module, "cv2", object())

    encode_calls = 0

    def fake_shrink(frame):
        nonlocal encode_calls
        encode_calls += 1
        return b"fake-jpeg"

    monkeypatch.setattr(vision_module, "shrink_jpeg", fake_shrink)

    static_frame = np.full((64, 64, 3), 80, np.uint8)

    class StaticFrameMedia:
        def get_frame(self):
            return static_frame

    camera = LatestCamera(
        StaticFrameMedia(),
        active=lambda now: False,
        capture_period_s=0.02,
        idle_heartbeat_s=0.25,
    )
    camera.start()
    try:
        deadline = time.monotonic() + 1.0
        while camera.take_latest() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert encode_calls == 1
        assert camera.stats().published == 1

        # Capture multiple unchanged idle frames before heartbeat elapses.
        time.sleep(0.11)
        stats_mid = camera.stats()
        assert stats_mid.captured >= 3
        assert stats_mid.published == 1
        assert encode_calls == 1
        assert camera.take_latest() is None

        # Once idle_heartbeat_s elapses, one heartbeat frame is encoded & published.
        deadline = time.monotonic() + 1.0
        heartbeat_jpeg = None
        while time.monotonic() < deadline:
            heartbeat_jpeg = camera.take_latest()
            if heartbeat_jpeg is not None:
                break
            time.sleep(0.01)
        assert heartbeat_jpeg == b"fake-jpeg"
        stats_end = camera.stats()
        assert stats_end.published >= 2
        assert encode_calls == stats_end.published
        assert encode_calls < stats_end.captured
    finally:
        camera.close()
        camera.join(timeout=2)


def test_motion_stillness_blocks_blurred_idle_scene_triggers(monkeypatch):
    monkeypatch.setattr(vision_module, "shrink_jpeg", lambda frame, **kw: b"jpeg")
    frames = [
        np.full((64, 64, 3), 50, np.uint8),
        np.full((64, 64, 3), 200, np.uint8),
    ]

    class SwitchingMedia:
        def __init__(self):
            self.idx = 0

        def get_frame(self):
            f = frames[min(self.idx, 1)]
            self.idx += 1
            return f

    still_flag = [True]
    cam = LatestCamera(
        SwitchingMedia(),
        active=lambda now: False,
        capture_period_s=0.02,
        idle_heartbeat_s=5.0,
        is_still=lambda: still_flag[0],
    )
    assert cam._capture(1.0) is True
    assert cam.take_latest() == b"jpeg"
    still_flag[0] = False
    # Moving head prevents false scene-change upload during idle.
    assert cam._capture(1.1) is False
    assert cam.take_latest() is None


def test_request_hd_emits_single_sliced_frame_on_cooldown():
    pytest.importorskip("cv2")
    frame = np.full((720, 1280, 3), 120, np.uint8)

    class StaticMedia:
        def get_frame(self):
            return frame

    cam = LatestCamera(StaticMedia(), active=lambda now: True, hd_cooldown_s=8.0)
    assert cam.request_hd(now=10.0, slices=4) is True
    assert cam._capture(10.1) is True
    captured = cam.take_latest_frame()
    assert captured is not None
    assert captured.hd is True
    assert captured.max_slice_nums == 4
    # Cooldown rejects immediate second HD request.
    assert cam.request_hd(now=12.0, slices=4) is False


def test_idle_camera_detects_gradual_luminance_drift(monkeypatch):
    if vision_module.cv2 is None:
        monkeypatch.setattr(vision_module, "cv2", object())

    encoded_values: list[int] = []

    def fake_shrink(frame):
        val = int(frame[0, 0, 0])
        encoded_values.append(val)
        return f"jpeg-{val}".encode()

    monkeypatch.setattr(vision_module, "shrink_jpeg", fake_shrink)

    levels = [80, 85, 90, 95]

    class DriftMedia:
        def __init__(self):
            self.idx = 0

        def get_frame(self):
            val = levels[min(self.idx, len(levels) - 1)]
            self.idx += 1
            return np.full((64, 64, 3), val, np.uint8)

    camera = LatestCamera(
        DriftMedia(),
        active=lambda now: False,
        capture_period_s=0.02,
        idle_heartbeat_s=10.0,
        scene_threshold=0.04,
    )
    camera.start()
    try:
        deadline = time.monotonic() + 1.0
        while camera.stats().published < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert encoded_values == [80, 95]
        assert camera.stats().captured >= 4
        assert camera.stats().changed == 2
        assert camera.take_latest() == b"jpeg-95"
    finally:
        camera.close()
        camera.join(timeout=2)
