"""Model-driven expressive gestures, recorded move adapter, and streaming director."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_MAX_TAG_LEN = 64
_EXPLICIT_TAG_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_NEGATION_PREFIX_RE = re.compile(
    r"(?:不要|不用|不需要|没必要|千万别|一点也不觉得|一点也不|别|并非|不是|"
    r"don['’]t\s+|do\s+not\s+|never\s+|stop\s+|not\s+)\s*$",
    re.IGNORECASE,
)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class GestureOffset:
    """Relative 6-DOF pose and antenna offsets added on top of Choreographer motion."""

    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    z: float = 0.0
    antennas: tuple[float, float] = (0.0, 0.0)
    body_yaw: float = 0.0
    x: float = 0.0
    y: float = 0.0


def scale_offset(offset: GestureOffset, factor: float) -> GestureOffset:
    """Scale all components of a ``GestureOffset`` by ``factor``."""
    return GestureOffset(
        roll=offset.roll * factor,
        pitch=offset.pitch * factor,
        yaw=offset.yaw * factor,
        z=offset.z * factor,
        antennas=(offset.antennas[0] * factor, offset.antennas[1] * factor),
        body_yaw=offset.body_yaw * factor,
        x=offset.x * factor,
        y=offset.y * factor,
    )


def add_offsets(a: GestureOffset, b: GestureOffset) -> GestureOffset:
    """Component-wise sum of two ``GestureOffset`` instances."""
    return GestureOffset(
        roll=a.roll + b.roll,
        pitch=a.pitch + b.pitch,
        yaw=a.yaw + b.yaw,
        z=a.z + b.z,
        antennas=(a.antennas[0] + b.antennas[0], a.antennas[1] + b.antennas[1]),
        body_yaw=a.body_yaw + b.body_yaw,
        x=a.x + b.x,
        y=a.y + b.y,
    )


@dataclass(frozen=True)
class GestureClip:
    """Time-bounded gesture trajectory with C1-smooth raised-cosine boundary fades."""

    name: str
    duration: float
    priority: int
    fn: Callable[[float], GestureOffset]

    def evaluate(self, t: float) -> GestureOffset:
        """Evaluate the clip at ``t`` seconds with C1 raised-cosine fade-in/fade-out."""
        if self.duration <= 0.0 or t <= 0.0 or t >= self.duration:
            return GestureOffset()
        fade = min(0.15, self.duration * 0.25)
        if fade > 0.0 and t < fade:
            envelope = 0.5 * (1.0 - math.cos(math.pi * t / fade))
        elif fade > 0.0 and t > self.duration - fade:
            envelope = 0.5 * (1.0 - math.cos(math.pi * (self.duration - t) / fade))
        else:
            envelope = 1.0
        return scale_offset(self.fn(t), envelope)


# -- Procedural gesture catalog ---------------------------------------------


def _nod_fn(t: float) -> GestureOffset:
    wave = math.sin(2 * math.pi * 1.8 * t)
    return GestureOffset(
        pitch=0.18 * max(-0.4, wave),
        z=-0.003 * abs(wave),
        antennas=(0.08 * wave, 0.08 * wave),
    )


def _shake_fn(t: float) -> GestureOffset:
    wave = math.sin(2 * math.pi * 2.1 * t)
    return GestureOffset(
        yaw=0.28 * wave,
        roll=-0.04 * wave,
        antennas=(-0.06, -0.06),
    )


def _curious_fn(t: float) -> GestureOffset:
    sway = math.sin(math.pi * t / 1.6)
    return GestureOffset(
        roll=0.22 * sway,
        pitch=-0.06 * sway,
        yaw=0.12 * sway,
        z=0.004 * sway,
        antennas=(0.22 * sway, -0.08 * sway),
        x=0.012 * sway,
    )


def _excited_fn(t: float) -> GestureOffset:
    bounce = math.sin(2 * math.pi * 2.5 * t)
    sway = math.sin(2 * math.pi * 1.25 * t)
    return GestureOffset(
        roll=0.10 * sway,
        pitch=-0.10 + 0.06 * bounce,
        z=0.010 * bounce,
        antennas=(0.35 * bounce, -0.35 * bounce),
        body_yaw=0.10 * sway,
        y=0.010 * sway,
    )


def _greet_fn(t: float) -> GestureOffset:
    bow = math.sin(math.pi * t / 1.6)
    wave = math.sin(2 * math.pi * 1.9 * t)
    return GestureOffset(
        roll=0.08 * bow,
        pitch=0.14 * math.sin(2 * math.pi * 0.625 * t),
        z=0.004 * bow,
        antennas=(0.15 + 0.30 * wave, 0.15 - 0.30 * wave),
        body_yaw=0.08 * math.sin(2 * math.pi * 0.625 * t),
    )


def _think_fn(t: float) -> GestureOffset:
    hold = math.sin(math.pi * t / 2.0)
    drift = math.sin(2 * math.pi * 0.5 * t)
    return GestureOffset(
        roll=0.12 * hold,
        pitch=-0.16 * hold,
        yaw=0.20 * hold + 0.03 * drift,
        z=0.003 * hold,
        antennas=(0.15 * hold, -0.12 * hold),
    )


def _empathy_fn(t: float) -> GestureOffset:
    hold = math.sin(math.pi * t / 1.8)
    return GestureOffset(
        roll=-0.18 * hold,
        pitch=0.10 * hold,
        z=-0.005 * hold,
        antennas=(-0.14 * hold, -0.14 * hold),
        x=0.010 * hold,
    )


def _look_left_fn(t: float) -> GestureOffset:
    hold = math.sin(math.pi * t / 1.4)
    return GestureOffset(
        roll=0.06 * hold,
        yaw=0.45 * hold,
        antennas=(0.12 * hold, -0.05 * hold),
    )


def _look_right_fn(t: float) -> GestureOffset:
    hold = math.sin(math.pi * t / 1.4)
    return GestureOffset(
        roll=-0.06 * hold,
        yaw=-0.45 * hold,
        antennas=(-0.05 * hold, 0.12 * hold),
    )


def _look_up_fn(t: float) -> GestureOffset:
    hold = math.sin(math.pi * t / 1.4)
    return GestureOffset(
        pitch=-0.26 * hold,
        z=0.008 * hold,
        antennas=(0.20 * hold, 0.20 * hold),
    )


def _look_down_fn(t: float) -> GestureOffset:
    hold = math.sin(math.pi * t / 1.4)
    return GestureOffset(
        pitch=0.26 * hold,
        z=-0.008 * hold,
        antennas=(-0.12 * hold, -0.12 * hold),
    )


def _dance_fn(t: float) -> GestureOffset:
    groove = math.sin(2 * math.pi * 1.25 * t)
    beat = math.sin(2 * math.pi * 2.5 * t)
    hip = math.sin(2 * math.pi * 0.625 * t)
    return GestureOffset(
        roll=0.16 * math.sin(2 * math.pi * 1.25 * t + 0.7),
        pitch=0.10 * beat,
        yaw=0.24 * groove,
        z=0.010 * beat,
        antennas=(0.38 * beat, -0.38 * beat),
        body_yaw=0.18 * hip,
        y=0.014 * groove,
    )


def _inspect_fn(t: float) -> GestureOffset:
    hold = math.sin(math.pi * t / 1.2)
    return GestureOffset(
        pitch=-0.04 * hold,
        z=0.003 * hold,
        antennas=(0.20 * hold, 0.20 * hold),
        x=0.018 * hold,
    )


GESTURE_CATALOG: dict[str, GestureClip] = {
    "dance": GestureClip("dance", duration=2.4, priority=90, fn=_dance_fn),
    "inspect": GestureClip("inspect", duration=1.2, priority=85, fn=_inspect_fn),
    "look_left": GestureClip("look_left", duration=1.4, priority=80, fn=_look_left_fn),
    "look_right": GestureClip("look_right", duration=1.4, priority=80, fn=_look_right_fn),
    "look_up": GestureClip("look_up", duration=1.4, priority=80, fn=_look_up_fn),
    "look_down": GestureClip("look_down", duration=1.4, priority=80, fn=_look_down_fn),
    "greet": GestureClip("greet", duration=1.6, priority=70, fn=_greet_fn),
    "nod": GestureClip("nod", duration=1.1, priority=60, fn=_nod_fn),
    "shake": GestureClip("shake", duration=1.2, priority=60, fn=_shake_fn),
    "excited": GestureClip("excited", duration=1.6, priority=50, fn=_excited_fn),
    "empathy": GestureClip("empathy", duration=1.8, priority=40, fn=_empathy_fn),
    "think": GestureClip("think", duration=2.0, priority=30, fn=_think_fn),
    "curious": GestureClip("curious", duration=1.6, priority=20, fn=_curious_fn),
}


# -- RecordedMove adapter ---------------------------------------------------


def _pose_to_xyz_rpy(pose: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Decompose a 4x4 homogeneous head pose into ``(x, y, z, roll, pitch, yaw)``."""
    mat = np.asarray(pose, dtype=float)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 head pose matrix, got {mat.shape}")
    sp = max(-1.0, min(1.0, -float(mat[2, 0])))
    pitch = math.asin(sp)
    if abs(sp) > 0.9999:
        roll = 0.0
        yaw = math.atan2(-float(mat[0, 1]), float(mat[1, 1]))
    else:
        roll = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
        yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    return float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3]), roll, pitch, yaw


class RecordedMoveClip(GestureClip):
    """Adapt a ``reachy_mini`` RecordedMove into a relative, fade-smoothed GestureClip."""

    def __init__(self, name: str, move: Any, *, priority: int = 55) -> None:
        duration = max(0.0, float(move.duration))
        head0, ant0, body0 = move.evaluate(0.0)
        x0, y0, z0, r0, p0, yw0 = _pose_to_xyz_rpy(head0)
        ant0_l = float(ant0[0])
        ant0_r = float(ant0[1])
        body0_f = float(body0)

        def _sample(t: float) -> GestureOffset:
            t_clamped = max(0.0, min(duration, t))
            head_t, ant_t, body_t = move.evaluate(t_clamped)
            xt, yt, zt, rt, pt, ywt = _pose_to_xyz_rpy(head_t)
            return GestureOffset(
                roll=_wrap(rt - r0),
                pitch=_wrap(pt - p0),
                yaw=_wrap(ywt - yw0),
                z=zt - z0,
                antennas=(float(ant_t[0]) - ant0_l, float(ant_t[1]) - ant0_r),
                body_yaw=_wrap(float(body_t) - body0_f),
                x=xt - x0,
                y=yt - y0,
            )

        super().__init__(name=name, duration=duration, priority=priority, fn=_sample)


def load_recorded_moves(library_name: str) -> dict[str, GestureClip]:
    """Load recorded moves from ``reachy_mini`` and adapt them as ``GestureClip``s."""
    try:
        from reachy_mini.motion.recorded_move import RecordedMoves
    except Exception as exc:  # noqa: BLE001
        logger.warning("reachy_mini RecordedMoves unavailable: %s", exc)
        return {}

    try:
        library = RecordedMoves(library_name)
        clips: dict[str, GestureClip] = {}
        for move_name in library.list_moves():
            try:
                move = library.get(move_name)
                prio = GESTURE_CATALOG[move_name].priority if move_name in GESTURE_CATALOG else 55
                clips[move_name] = RecordedMoveClip(move_name, move, priority=prio)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to adapt recorded move %r from %s: %s", move_name, library_name, exc
                )
        return clips
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load recorded moves library %s: %s", library_name, exc)
        return {}


# -- Streaming bilingual gesture director -----------------------------------

_INTENT_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "dance",
        re.compile(
            r"\b(?:dance|dancing|boogie|groove|party)\b|跳舞|舞蹈|跳支舞|跳个舞|扭一扭|摇摆",
            re.IGNORECASE,
        ),
    ),
    (
        "look_left",
        re.compile(
            r"\b(?:look\s+left|to\s+(?:the|your|my)\s+left|on\s+(?:the|your|my)\s+left)\b"
            r"|向左看|往左看|看左边|左边",
            re.IGNORECASE,
        ),
    ),
    (
        "look_right",
        re.compile(
            r"\b(?:look\s+right|to\s+(?:the|your|my)\s+right|on\s+(?:the|your|my)\s+right)\b"
            r"|向右看|往右看|看右边|右边",
            re.IGNORECASE,
        ),
    ),
    (
        "look_up",
        re.compile(
            r"\b(?:look\s+up|look\s+upward|above\s+you|at\s+the\s+ceiling)\b"
            r"|抬头|往上看|向上看|看上面|天上",
            re.IGNORECASE,
        ),
    ),
    (
        "look_down",
        re.compile(
            r"\b(?:look\s+down|look\s+downward|below\s+you|at\s+the\s+floor)\b"
            r"|低头|往下看|向下看|看下面|地上",
            re.IGNORECASE,
        ),
    ),
    (
        "greet",
        re.compile(
            r"\b(?:hello|hi|hey\s+there|good\s+(?:morning|afternoon|evening)|"
            r"nice\s+to\s+meet\s+you|welcome|greetings)\b"
            r"|你好|您好|早上好|下午好|晚上好|很高兴认识你|欢迎|打招呼|嗨",
            re.IGNORECASE,
        ),
    ),
    (
        "nod",
        re.compile(
            r"\b(?:yes|yeah|yep|indeed|certainly|absolutely|of\s+course|i\s+agree|"
            r"agreed|nod|nodding|got\s+it|makes\s+sense|exactly)\b"
            r"|点头|是的|没错|对的|当然|好的|好呀|好哒|同意|明白了|确实|没问题|没有问题",
            re.IGNORECASE,
        ),
    ),
    (
        "shake",
        re.compile(
            r"\b(?:no(?!\s+(?:problem|worries|doubt))|nope|nah|never|not\s+really|"
            r"i\s+disagree|unfortunately\s+not|shake\s+(?:my\s+)?head|can't\s+do\s+that)\b"
            r"|摇头|不是|不对|不行|不可以|不能|没有(?!问题)|抱歉不能|不同意",
            re.IGNORECASE,
        ),
    ),
    (
        "excited",
        re.compile(
            r"\b(?:awesome|amazing|wonderful|fantastic|excited|exciting|yay|woohoo|"
            r"hooray|brilliant|love\s+it|so\s+cool)\b"
            r"|太棒了|太好了|好棒|真棒|好开心|兴奋|激动|哇塞|厉害|太赞了|太酷了",
            re.IGNORECASE,
        ),
    ),
    (
        "empathy",
        re.compile(
            r"\b(?:sorry\s+to\s+hear|i\s+understand|that\s+must\s+be\s+hard|"
            r"take\s+care|feel\s+better|hug|sympath(?:y|ize)|don't\s+worry|it's\s+okay)\b"
            r"|别难过|抱抱|理解你|辛苦了|心疼|没关系|安慰|保重|加油",
            re.IGNORECASE,
        ),
    ),
    (
        "think",
        re.compile(
            r"\b(?:hmm+|let\s+me\s+think|thinking|let\s+me\s+see|consider|ponder|"
            r"wait\s+a\s+second|good\s+question)\b"
            r"|我想想|想想|思考|让我想想|考虑一下|嗯\.\.\.|沉思|好问题",
            re.IGNORECASE,
        ),
    ),
    (
        "curious",
        re.compile(
            r"\b(?:curious|wonder|wondering|interesting|fascinating|tell\s+me\s+more|"
            r"what's\s+that|intriguing)\b|\breally\?"
            r"|好奇|想知道|有意思|真有趣|怎么回事|真的吗|这是什么|挺有意思",
            re.IGNORECASE,
        ),
    ),
)


class GestureDirector:
    """Parse streaming inline action tags and bilingual cues into ``GestureClip`` triggers."""

    def __init__(
        self,
        *,
        min_gap_s: float = 2.0,
        recorded_moves: Mapping[str, GestureClip] | None = None,
    ) -> None:
        self._min_gap_s = min_gap_s
        self._recorded_moves: dict[str, GestureClip] = (
            dict(recorded_moves) if recorded_moves is not None else {}
        )
        self._tag_buf = ""
        self._turn_text = ""
        self._cue_start = 0
        self._used_gestures: set[str] = set()
        self._last_trigger_at = float("-inf")
        self._last_priority = -1

    def reset_turn(self) -> None:
        """Reset per-turn text accumulation, used-gesture set, and partial tag buffer."""
        self._tag_buf = ""
        self._turn_text = ""
        self._cue_start = 0
        self._used_gestures.clear()

    def feed_text(self, fragment: str, now: float) -> tuple[str, GestureClip | None]:
        """Strip ``<act:.../>`` / ``[act:...]`` tags and return ``(clean_text, clip)``."""
        clean, explicit_names = self._strip_tags(fragment)
        if clean:
            self._turn_text += clean

        candidates: list[GestureClip] = []
        for name in explicit_names:
            clip = self._lookup(name)
            if clip is not None and self._can_trigger(clip, now):
                candidates.append(clip)

        if candidates:
            chosen = max(candidates, key=lambda c: c.priority)
            self._record_trigger(chosen, now)
            self._cue_start = len(self._turn_text)
            return clean, chosen

        window = self._turn_text[self._cue_start :]
        if window:
            max_blocked_end = 0
            for name, pattern in _INTENT_CUES:
                if name in self._used_gestures:
                    continue
                clip = self._lookup(name)
                if clip is None:
                    continue
                match = pattern.search(window)
                if match is None:
                    continue
                prefix_start = max(0, match.start() - 12)
                prefix_text = window[prefix_start : match.start()]
                if _NEGATION_PREFIX_RE.search(prefix_text) and not (
                    name == "empathy" and "别难过" in match.group(0)
                ):
                    max_blocked_end = max(max_blocked_end, match.end())
                    continue
                if self._can_trigger(clip, now):
                    self._record_trigger(clip, now)
                    self._cue_start = len(self._turn_text)
                    return clean, clip
                max_blocked_end = max(max_blocked_end, match.end())
            if max_blocked_end > 0:
                self._cue_start += max_blocked_end

        return clean, None

    def _lookup(self, name: str) -> GestureClip | None:
        if name in self._recorded_moves:
            return self._recorded_moves[name]
        return GESTURE_CATALOG.get(name)

    def _can_trigger(self, clip: GestureClip, now: float) -> bool:
        if clip.name in self._used_gestures:
            return False
        if now - self._last_trigger_at >= self._min_gap_s:
            return True
        return clip.priority > self._last_priority

    def _record_trigger(self, clip: GestureClip, now: float) -> None:
        self._used_gestures.add(clip.name)
        self._last_trigger_at = now
        self._last_priority = clip.priority

    def _strip_tags(self, fragment: str) -> tuple[str, list[str]]:
        self._tag_buf += fragment
        out: list[str] = []
        tags: list[str] = []

        while self._tag_buf:
            idx_lt = self._tag_buf.find("<")
            idx_lb = self._tag_buf.find("[")
            if idx_lt < 0 and idx_lb < 0:
                out.append(self._tag_buf)
                self._tag_buf = ""
                break

            if idx_lt < 0:
                idx = idx_lb
            elif idx_lb < 0:
                idx = idx_lt
            else:
                idx = min(idx_lt, idx_lb)

            if idx > 0:
                out.append(self._tag_buf[:idx])
                self._tag_buf = self._tag_buf[idx:]

            prefix = "<act:" if self._tag_buf[0] == "<" else "[act:"
            if self._tag_buf.startswith(prefix):
                close_char = ">" if prefix[0] == "<" else "]"
                end_idx = self._tag_buf.find(close_char, len(prefix))
                if end_idx >= 0:
                    raw_body = self._tag_buf[len(prefix) : end_idx]
                    if close_char == ">" and raw_body.endswith("/"):
                        raw_body = raw_body[:-1]
                    name = raw_body.strip().lower()
                    if _EXPLICIT_TAG_NAME_RE.match(name):
                        tags.append(name)
                        self._tag_buf = self._tag_buf[end_idx + 1 :]
                        continue
                    out.append(self._tag_buf[0])
                    self._tag_buf = self._tag_buf[1:]
                    continue

                # Incomplete tag: hold in buffer only while it looks well-formed.
                body = self._tag_buf[len(prefix) :]
                if (
                    len(self._tag_buf) <= _MAX_TAG_LEN
                    and "\n" not in body
                    and "<" not in body
                    and "[" not in body
                ):
                    break
                out.append(self._tag_buf[0])
                self._tag_buf = self._tag_buf[1:]
                continue

            # Partial prefix of "<act:" or "[act:" (1..4 chars).
            if prefix.startswith(self._tag_buf):
                break

            out.append(self._tag_buf[0])
            self._tag_buf = self._tag_buf[1:]

        return "".join(out), tags
