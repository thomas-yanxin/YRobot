"""Two-tier acoustic barge-in qualification tests."""

from collections.abc import Iterable

import numpy as np

from yrobot.audio import EchoMatch
from yrobot.barge import BargeConfig, BargeDecision, BargeDetector

FRAME_SAMPLES = 320


def _speech_frame(index: int) -> np.ndarray:
    offset = index * FRAME_SAMPLES
    t = (np.arange(FRAME_SAMPLES) + offset) / 16_000
    return (0.03 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _run(
    detector: BargeDetector,
    matches: Iterable[EchoMatch],
    frames: int,
    *,
    raw_pattern: list[bool] | None = None,
    constant: bool = False,
) -> tuple[BargeDecision | None, int]:
    values = list(matches)
    match_index = 0

    def echo_match(candidate, now):
        nonlocal match_index
        value = values[min(match_index, len(values) - 1)]
        match_index += 1
        return value

    streak = 0
    decision = None
    for index in range(frames):
        raw = True if raw_pattern is None else raw_pattern[index]
        streak = streak + 1 if raw else 0
        frame = np.full(FRAME_SAMPLES, 0.03, np.float32) if constant else _speech_frame(index)
        decision = detector.process(
            frame,
            voiced=streak >= 3,
            raw_streak=streak,
            now=index * 0.02,
            echo_match=echo_match,
        )
        if decision is not None:
            break
    return decision, match_index


def test_clear_near_end_speech_takes_fast_soft_then_hard_path():
    detector = BargeDetector(BargeConfig())
    # First 7 frames (140 ms): soft duck tier without hard commit.
    decision_soft, _ = _run(
        detector,
        [EchoMatch(similarity=0.2, unexplained_db=-32.0)],
        frames=7,
    )
    assert decision_soft is not None
    assert decision_soft.path == "fast"
    assert decision_soft.tier == "soft"
    assert detector.duck_active is True

    # Continuing to 18 frames (360 ms) promotes to hard commit.
    decision_hard = None
    for index in range(7, 19):
        decision_hard = detector.process(
            _speech_frame(index),
            voiced=True,
            raw_streak=index + 1,
            now=index * 0.02,
            echo_match=lambda _cand, _now: EchoMatch(similarity=0.2, unexplained_db=-32.0),
        )
        if decision_hard is not None:
            break
    assert decision_hard is not None
    assert decision_hard.path == "fast"
    assert decision_hard.tier == "hard"
    assert 340 <= decision_hard.evidence_ms <= 380
    assert detector.duck_active is False


def test_weak_double_talk_uses_safe_confirmation():
    detector = BargeDetector(BargeConfig())
    decision, _ = _run(
        detector,
        [EchoMatch(similarity=0.88, unexplained_db=-40.0)],
        frames=30,
    )
    assert decision is not None
    assert decision.path == "safe"
    assert 490 <= decision.evidence_ms <= 520


def test_playback_echo_never_interrupts():
    detector = BargeDetector(BargeConfig())
    decision, _ = _run(
        detector,
        [EchoMatch(similarity=0.94, unexplained_db=-49.0)],
        frames=35,
    )
    assert decision is None


def test_short_dc_like_head_bump_does_not_take_fast_path():
    detector = BargeDetector(BargeConfig())
    decision, _ = _run(
        detector,
        [EchoMatch(similarity=0.2, unexplained_db=-26.0)],
        frames=9,
        constant=True,
    )
    assert decision is None


def test_short_xvf_suppression_gap_preserves_real_barge():
    detector = BargeDetector(BargeConfig())
    pattern = [True] * 8 + [False] + [True] * 24
    decision, _ = _run(
        detector,
        [EchoMatch(similarity=0.4, unexplained_db=-39.0)],
        frames=len(pattern),
        raw_pattern=pattern,
    )
    assert decision is not None
    assert decision.path == "safe"


def test_crisp_plosive_speech_with_moderate_crest_takes_fast_path():
    detector = BargeDetector(BargeConfig())
    # Build 7 frames (140 ms) with a crisp plosive peak giving 7.0 < crest <= 8.5.
    frames = [_speech_frame(i) for i in range(7)]
    peak_val = float(np.sqrt(np.mean(np.square(frames[0])))) * 7.8
    frames[3] = frames[3].copy()
    frames[3][10] = peak_val
    candidate = np.concatenate(frames)
    crest = float(np.max(np.abs(candidate))) / float(np.sqrt(np.mean(np.square(candidate))))
    assert 7.0 < crest <= 8.5

    decision = None
    for idx, frame in enumerate(frames):
        decision = detector.process(
            frame,
            voiced=(idx + 1) >= 3,
            raw_streak=idx + 1,
            now=idx * 0.02,
            echo_match=lambda _cand, _now: EchoMatch(similarity=0.2, unexplained_db=-30.0),
        )
    assert decision is not None
    assert decision.path == "fast"
    assert decision.tier == "soft"


def test_impulsive_knock_above_crest_ceiling_is_blocked_from_fast_path():
    detector = BargeDetector(BargeConfig())
    frames = [_speech_frame(i) for i in range(7)]
    frames[3] = frames[3].copy()
    frames[3][10] = 0.5  # strong impulsive knock -> crest > 8.5
    candidate = np.concatenate(frames)
    crest = float(np.max(np.abs(candidate))) / float(np.sqrt(np.mean(np.square(candidate))))
    assert crest > 8.5

    decision = None
    for idx, frame in enumerate(frames):
        decision = detector.process(
            frame,
            voiced=(idx + 1) >= 3,
            raw_streak=idx + 1,
            now=idx * 0.02,
            echo_match=lambda _cand, _now: EchoMatch(similarity=0.2, unexplained_db=-26.0),
        )
    assert decision is None
