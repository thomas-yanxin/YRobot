"""Unit tests for procedural gestures, RecordedMove adapter, and GestureDirector."""

import logging
import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from yrobot.gesture import (
    GESTURE_CATALOG,
    GestureClip,
    GestureDirector,
    GestureOffset,
    RecordedMoveClip,
    load_recorded_moves,
)
from yrobot.motion import Choreographer, rpy_pose

EXPECTED_GESTURES = {
    "nod",
    "shake",
    "curious",
    "excited",
    "greet",
    "think",
    "empathy",
    "look_left",
    "look_right",
    "look_up",
    "look_down",
    "dance",
    "inspect",
}


def test_gesture_offset_is_frozen_and_zero_default():
    off = GestureOffset()
    assert off.roll == 0.0
    assert off.pitch == 0.0
    assert off.yaw == 0.0
    assert off.z == 0.0
    assert off.antennas == (0.0, 0.0)
    assert off.body_yaw == 0.0
    with pytest.raises(FrozenInstanceError):
        off.yaw = 0.5  # type: ignore[misc]


def test_gesture_clip_c1_boundary_smoothness():
    # Constant non-zero fn tests that the raised-cosine envelope enforces C1 zeros.
    clip = GestureClip(
        name="step",
        duration=1.0,
        priority=50,
        fn=lambda _t: GestureOffset(roll=0.2, pitch=0.3, yaw=0.4, z=0.01, antennas=(0.2, -0.2)),
    )
    assert clip.evaluate(-0.1) == GestureOffset()
    assert clip.evaluate(0.0) == GestureOffset()
    assert clip.evaluate(1.0) == GestureOffset()
    assert clip.evaluate(1.2) == GestureOffset()

    eps = 1e-4
    start_slope = clip.evaluate(eps).yaw / eps
    end_slope = clip.evaluate(1.0 - eps).yaw / eps
    assert abs(start_slope) < 0.02
    assert abs(end_slope) < 0.02

    # Continuous in value and slope across fade=0.15 and duration-fade=0.85.
    dt = 1e-4
    for knot in (0.15, 0.85):
        v_left = clip.evaluate(knot - dt).yaw
        v_mid = clip.evaluate(knot).yaw
        v_right = clip.evaluate(knot + dt).yaw
        assert math.isclose(v_mid, 0.4, abs_tol=1e-9)
        left_deriv = (v_mid - v_left) / dt
        right_deriv = (v_right - v_mid) / dt
        assert abs(left_deriv - right_deriv) < 0.02


def test_gesture_catalog_completeness_and_safety():
    assert set(GESTURE_CATALOG) == EXPECTED_GESTURES
    for name, clip in GESTURE_CATALOG.items():
        assert clip.name == name
        assert clip.duration > 0.0
        assert clip.evaluate(0.0) == GestureOffset()
        assert clip.evaluate(clip.duration) == GestureOffset()
        for step in range(1, 50):
            t = clip.duration * step / 50
            off = clip.evaluate(t)
            assert abs(off.roll) <= Choreographer.MAX_PITCH_ROLL
            assert abs(off.pitch) <= Choreographer.MAX_PITCH_ROLL
            assert abs(off.yaw) <= Choreographer.MAX_HEAD_BODY_DELTA
            assert abs(off.z) <= 0.035


class FakeRecordedMove:
    """Minimal stand-in for reachy_mini.motion.recorded_move.RecordedMove."""

    def __init__(self, duration: float = 1.0) -> None:
        self.duration = duration

    def evaluate(self, t: float):
        # Non-zero t=0 pose to verify relative offset subtraction.
        pitch = 0.2 + 0.25 * math.sin(math.pi * t / self.duration)
        yaw = -0.3 + 0.4 * math.sin(math.pi * t / self.duration)
        roll = 0.1
        z = 0.01 + 0.005 * math.sin(math.pi * t / self.duration)
        head = rpy_pose(roll, pitch, yaw, z)
        antennas = np.array([0.2 + 0.3 * math.sin(math.pi * t / self.duration), -0.1])
        body_yaw = -0.5 + 0.15 * math.sin(math.pi * t / self.duration)
        return head, antennas, body_yaw


def test_recorded_move_clip_computes_relative_offsets_with_fade():
    clip = RecordedMoveClip("custom_wave", FakeRecordedMove(duration=1.0), priority=65)
    assert isinstance(clip, GestureClip)
    assert clip.evaluate(0.0) == GestureOffset()
    assert clip.evaluate(1.0) == GestureOffset()

    mid = clip.evaluate(0.5)
    assert math.isclose(mid.roll, 0.0, abs_tol=1e-6)
    assert math.isclose(mid.pitch, 0.25, abs_tol=1e-6)
    assert math.isclose(mid.yaw, 0.4, abs_tol=1e-6)
    assert math.isclose(mid.z, 0.005, abs_tol=1e-6)
    assert math.isclose(mid.antennas[0], 0.3, abs_tol=1e-6)
    assert math.isclose(mid.antennas[1], 0.0, abs_tol=1e-6)
    assert math.isclose(mid.body_yaw, 0.15, abs_tol=1e-6)


def test_load_recorded_moves_adapts_library(monkeypatch):
    class FakeLibrary:
        def __init__(self, name: str) -> None:
            self.name = name

        def list_moves(self):
            return ["wave", "nod"]

        def get(self, name: str):
            return FakeRecordedMove(duration=1.2)

    monkeypatch.setattr("reachy_mini.motion.recorded_move.RecordedMoves", FakeLibrary)
    clips = load_recorded_moves("pollen-robotics/fake-lib")
    assert set(clips) == {"wave", "nod"}
    assert isinstance(clips["wave"], RecordedMoveClip)
    assert clips["nod"].priority == GESTURE_CATALOG["nod"].priority


def test_load_recorded_moves_returns_empty_on_failure(monkeypatch, caplog):
    def failing_library(_name: str):
        raise RuntimeError("offline")

    monkeypatch.setattr("reachy_mini.motion.recorded_move.RecordedMoves", failing_library)
    with caplog.at_level(logging.WARNING):
        clips = load_recorded_moves("pollen-robotics/unavailable")
    assert clips == {}
    assert any("Failed to load recorded moves library" in r.message for r in caplog.records)


def test_director_strips_streaming_partial_tags():
    custom = RecordedMoveClip("happy_hop", FakeRecordedMove(duration=0.8), priority=75)
    director = GestureDirector(recorded_moves={"happy_hop": custom})

    chunks = ["Hey <", "act:n", "od/> there, <3 ", "[act", ":happy_h", "op]!", " [info]"]
    cleaned = []
    triggered = []
    for i, chunk in enumerate(chunks):
        text, clip = director.feed_text(chunk, now=float(i * 3))
        cleaned.append(text)
        if clip is not None:
            triggered.append(clip.name)

    assert "".join(cleaned) == "Hey  there, <3 ! [info]"
    assert triggered == ["nod", "happy_hop"]


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["Let's ", "dance together!"], "dance"),
        (["我要", "跳舞了！"], "dance"),
        (["Please look ", "left over there."], "look_left"),
        (["往左", "看一眼"], "look_left"),
        (["Look right ", "please."], "look_right"),
        (["看右", "边！"], "look_right"),
        (["Look up ", "at the sky."], "look_up"),
        (["请抬", "头"], "look_up"),
        (["Look down ", "carefully."], "look_down"),
        (["请低", "头"], "look_down"),
        (["Hello ", "friend!"], "greet"),
        (["你", "好呀"], "greet"),
        (["Yes, ", "I agree."], "nod"),
        (["没错，", "我同意。"], "nod"),
        (["Nope, ", "that won't work."], "shake"),
        (["不行，", "不能这样。"], "shake"),
        (["That is ", "awesome!"], "excited"),
        (["太棒", "了！"], "excited"),
        (["I understand, ", "take care."], "empathy"),
        (["别难", "过，抱抱。"], "empathy"),
        (["Hmm, ", "let me think."], "think"),
        (["让我想", "想看。"], "think"),
        (["That sounds ", "curious!"], "curious"),
        (["真有", "意思！"], "curious"),
    ],
)
def test_director_bilingual_cues_across_chunks(chunks, expected):
    director = GestureDirector()
    triggered = []
    for i, chunk in enumerate(chunks):
        _, clip = director.feed_text(chunk, now=float(i) * 0.1)
        if clip is not None:
            triggered.append(clip.name)
    assert expected in triggered


def test_director_cooldown_preemption_dedup_and_reset():
    director = GestureDirector(min_gap_s=2.0)

    # Trigger low-priority think (30) at t=0.0.
    _, c1 = director.feed_text("Hmm, let me think.", now=0.0)
    assert c1 is not None and c1.name == "think"

    # Lower-priority curious (20) inside cooldown is suppressed.
    _, c2 = director.feed_text("That's curious.", now=0.5)
    assert c2 is None

    # Strictly higher-priority dance (90) preempts inside cooldown.
    _, c3 = director.feed_text("Let's dance!", now=0.8)
    assert c3 is not None and c3.name == "dance"

    # Same gesture cannot repeat in the same turn even after cooldown.
    _, c4 = director.feed_text("<act:dance/>", now=5.0)
    assert c4 is None

    # Partial tag left in buffer is discarded by reset_turn(), and same gesture works again.
    text, c5 = director.feed_text("Wait <act:no", now=5.5)
    assert text == "Wait "
    assert c5 is None
    director.reset_turn()

    text2, c6 = director.feed_text("<act:dance/>", now=8.0)
    assert text2 == ""
    assert c6 is not None and c6.name == "dance"


def test_no_problem_does_not_trigger_shake():
    director = GestureDirector()
    _, clip = director.feed_text("No problem, I can help.", now=0.0)
    assert clip is None or clip.name != "shake"


def test_negation_guard_blocks_trapped_intent_cues():
    director = GestureDirector(min_gap_s=0.0)
    for text in ("别摇头了，认真听我说。", "不要低头，看前方。", "不用跳舞了，聊会儿天。"):
        director.reset_turn()
        _, clip = director.feed_text(text, now=1.0)
        assert clip is None


def test_recorded_move_preserves_full_6dof_xy_translation():
    from reachy_mini.utils import create_head_pose

    class TranslationMove:
        duration = 1.0

        def evaluate(self, t: float):
            u = math.sin(math.pi * t)
            return (
                create_head_pose(x=24.0 * u, y=-18.0 * u, z=10.0 * u, mm=True),
                np.array([0.0, 0.0]),
                0.0,
            )

    clip = RecordedMoveClip("lean", TranslationMove())
    mid = clip.evaluate(0.5)
    assert math.isclose(mid.x, 0.024, abs_tol=1e-4)
    assert math.isclose(mid.y, -0.018, abs_tol=1e-4)
    assert math.isclose(mid.z, 0.010, abs_tol=1e-4)
