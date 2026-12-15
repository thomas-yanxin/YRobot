"""Session rotation policy and small cross-session conversation memory."""

from __future__ import annotations

import re
from collections import deque


class RotationPolicy:
    """Rotate over budget at a quiet boundary, or forcibly after a grace period."""

    def __init__(self, time_budget_s: float, kv_budget: float, grace_s: float = 15.0) -> None:
        self._time_budget_s = time_budget_s
        self._kv_budget = kv_budget
        self._grace_s = grace_s
        self._over_since_s: float | None = None

    def reset(self) -> None:
        """Start the budget clock for a new gateway session."""
        self._over_since_s = None

    def should_rotate(self, *, elapsed_s: float, kv_tokens: float, quiet: bool) -> bool:
        over = elapsed_s > self._time_budget_s or kv_tokens > self._kv_budget
        if not over:
            self._over_since_s = None
            return False
        if self._over_since_s is None:
            self._over_since_s = elapsed_s
        return quiet or elapsed_s - self._over_since_s >= self._grace_s


class ConversationMemory:
    """Carry a bounded assistant-side continuity hint across gateway sessions.

    The duplex protocol does not expose user transcripts, so this deliberately
    avoids pretending to be a full transcript.  It retains only recent clean
    assistant text and tells the next session not to mention the transport
    rollover.
    """

    def __init__(self, max_chars: int = 360) -> None:
        self._max_chars = max_chars
        self._turns: deque[str] = deque()
        self._current: list[str] = []
        self._chars = 0
        self._face_present: bool | None = None
        self._gaze_deg: float | None = None
        self._last_event: str | None = None

    def update_context(
        self,
        *,
        face_present: bool | None = None,
        gaze_deg: float | None = None,
        last_event: str | None = None,
    ) -> None:
        """Record latest physical/social anchor for the next rotated session."""
        if face_present is not None:
            self._face_present = face_present
        if gaze_deg is not None:
            self._gaze_deg = gaze_deg
        if last_event is not None:
            self._last_event = last_event

    def append_assistant(self, text: str) -> None:
        if text:
            self._current.append(text)

    def mark_turn_end(self) -> None:
        turn = re.sub(r"\s+", " ", "".join(self._current)).strip()
        self._current.clear()
        if not turn:
            return
        self._turns.append(turn)
        self._chars += len(turn)
        while self._chars > self._max_chars and len(self._turns) > 1:
            self._chars -= len(self._turns.popleft())

    def prompt(self, base_prompt: str) -> str:
        parts = list(self._turns)
        current = re.sub(r"\s+", " ", "".join(self._current)).strip()
        if current:
            parts.append(current)
        if not parts and self._face_present is None and self._last_event is None:
            return base_prompt
        lines = [
            base_prompt,
            "Transport continuity note: a realtime session was rotated. "
            "Continue naturally without mentioning the restart.",
        ]
        ctx: list[str] = []
        if self._face_present is not None:
            ctx.append(f"user_face={'present' if self._face_present else 'absent'}")
        if self._gaze_deg is not None:
            ctx.append(f"head_yaw_deg={self._gaze_deg:.0f}")
        if self._last_event:
            ctx.append(f"recent_event={self._last_event}")
        if ctx:
            lines.append(f"Physical context: {', '.join(ctx)}.")
        if parts:
            tail = " ".join(parts)[-self._max_chars :]
            lines.append(f"Your recent spoken output was: {tail}")
        return "\n".join(lines)
