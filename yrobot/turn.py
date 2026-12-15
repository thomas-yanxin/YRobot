"""Barge-in turn gate for client-owned interruption boundaries.

``force_listen`` is a per-input override, not a sticky server state, while
``response_id`` identifies one output branch rather than a conversational
turn. Interruption is therefore client-owned with a three-phase state machine:

* ``OPEN``: normal full-duplex output is admitted;
* ``FORCING``: a hard barge-in latched and locally discarded playback; every
  complete 1 s input carries ``force_listen`` until a causal ``listen`` ACK;
* ``FALLBACK_QUIET``: only used when a gateway omits ``input_id`` on ``listen``
  deltas, requiring ``QUIET_S`` of silence before releasing back to ``OPEN``.

When a gateway echoes ``input_id`` on ``listen`` deltas, matching the latest
forced ``input_id`` immediately transitions ``FORCING`` -> ``OPEN``, trusting
native ``<|listen|>`` turn-taking thereafter without re-arming ``force_listen``.

Pure logic over injected timestamps — no I/O, fully unit-testable.
"""

from __future__ import annotations

from enum import Enum

QUIET_S = 0.45  # user silence fallback when gateway omits input_id on listen
LATCH_CAP_S = 12.0  # reconnect instead of ever replaying an uncertain old turn


class TurnPhase(Enum):
    """Explicit state machine for interruption turn boundaries."""

    OPEN = "open"
    FORCING = "forcing"
    FALLBACK_QUIET = "fallback_quiet"


class TurnGate:
    """Decides, per event, whether to barge, force-listen, or discard audio."""

    def __init__(self) -> None:
        self._phase = TurnPhase.OPEN
        self._latched_at = 0.0
        self._unacked_since: float | None = None
        self._backlog_flush_pending = False
        self._last_force_at = -1e9
        self._last_force_captured_at = -1e9
        self._last_forced_input_id = ""
        self._last_voice_at = -1e9
        self._last_listen_at = -1e9

    @property
    def phase(self) -> TurnPhase:
        return self._phase

    @property
    def latched(self) -> bool:
        return self._phase != TurnPhase.OPEN

    def user_frame(self, voiced: bool, robot_audible: bool, now: float) -> bool:
        """Register one VAD frame; return True when an interruption starts."""
        if not voiced:
            return False
        self._last_voice_at = now
        if robot_audible and self._phase == TurnPhase.OPEN:
            self._phase = TurnPhase.FORCING
            self._latched_at = now
            self._unacked_since = now
            self._backlog_flush_pending = True
            self._last_forced_input_id = ""
            self._last_force_at = -1e9
            self._last_force_captured_at = -1e9
            self._last_listen_at = -1e9
            return True
        if self._phase == TurnPhase.FALLBACK_QUIET:
            # Unidentified gateways lack input_id causality; newer speech
            # invalidates the earlier unidentified listen boundary.
            self._phase = TurnPhase.FORCING
            self._unacked_since = None
        return False

    def model_audio(self, now: float, response_id: str = "") -> bool:
        """Return whether an audio branch belongs after the safe boundary."""
        return self._model_output(now)

    def model_text(self, now: float, response_id: str = "") -> bool:
        """Return whether a text branch belongs after the safe boundary."""
        return self._model_output(now)

    def model_listen(self, now: float, input_id: str = "") -> bool:
        """Accept a causally valid listen after the latest sent force.

        Gateways that echo ``input_id`` unlock directly to ``OPEN`` as soon as
        the forced unit is acknowledged. Gateways that omit ``input_id`` enter
        ``FALLBACK_QUIET`` and require ``QUIET_S`` before unlocking.
        """
        if self._phase != TurnPhase.FORCING:
            return False
        if not self._last_forced_input_id:
            return False
        if self._last_force_at < self._latched_at or now < self._last_force_at:
            return False

        if input_id:
            if input_id != self._last_forced_input_id:
                return False
            self._unlatch()
            return True

        if self._last_voice_at > self._last_force_captured_at:
            return False
        self._last_listen_at = now
        self._unacked_since = None
        self._phase = TurnPhase.FALLBACK_QUIET
        return True

    def consume_flush_backlog(self) -> bool:
        """Return whether a one-shot uplink backlog flush is pending, and clear it."""
        pending = self._backlog_flush_pending
        self._backlog_flush_pending = False
        return pending

    def chunk_force_listen(self) -> bool:
        """Whether this complete inference unit must carry force_listen."""
        return self._phase == TurnPhase.FORCING

    def force_sent(
        self,
        input_id: str,
        now: float,
        captured_at: float | None = None,
    ) -> None:
        """Record a forced unit at the point the network sender transmits it."""
        if self._phase != TurnPhase.FORCING:
            return
        self._last_force_at = now
        self._last_force_captured_at = now if captured_at is None else captured_at
        self._last_forced_input_id = input_id
        if self._unacked_since is None:
            self._unacked_since = now

    def timed_out(self, now: float) -> bool:
        """An uncertain old turn must trigger reconnect, never auto-release."""
        return (
            self._phase == TurnPhase.FORCING
            and self._unacked_since is not None
            and (now - self._unacked_since) >= LATCH_CAP_S
        )

    def _model_output(self, now: float) -> bool:
        if self._phase == TurnPhase.OPEN:
            return True
        if (
            self._phase == TurnPhase.FALLBACK_QUIET
            and self._last_listen_at >= self._last_force_at
            and now - self._last_voice_at >= QUIET_S
        ):
            self._unlatch()
            return True
        # Pre-ACK or pre-quiet output is stale: remain forcing until ACKed.
        self._phase = TurnPhase.FORCING
        if self._unacked_since is None:
            self._unacked_since = now
        return False

    def _unlatch(self) -> None:
        self._phase = TurnPhase.OPEN
        self._last_forced_input_id = ""
        self._unacked_since = None
        self._backlog_flush_pending = False
