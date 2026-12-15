"""Physical proprioception detectors over Reachy Mini's antenna, IMU, and face telemetry.

Pure stateful detectors over polled sensor snapshots — no threads, no hardware
I/O, safe when optional sensors (such as IMU on Lite) are unavailable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProprioceptionEvent:
    """One debounced physical or social-presence event."""

    kind: str  # "antenna_left" | "antenna_right" | "imu_shock" | "face_enter" | "face_leave"
    timestamp: float
    detail: str = ""


class AntennaPressDetector:
    """Detect intentional finger deflections on the semi-passive antenna joints."""

    def __init__(
        self,
        *,
        threshold_rad: float = 0.25,
        hold_s: float = 0.10,
        cooldown_s: float = 0.60,
        settle_s: float = 0.35,
    ) -> None:
        self._threshold = threshold_rad
        self._hold_s = hold_s
        self._cooldown_s = cooldown_s
        self._settle_s = settle_s
        self._suppressed_until = -1e9
        self._press_start: list[float | None] = [None, None]
        self._latched: list[bool] = [False, False]
        self._cooldown_until: list[float] = [-1e9, -1e9]

    def process(
        self,
        present: Sequence[float] | None,
        commanded: Sequence[float],
        *,
        suppress: bool,
        now: float,
    ) -> list[ProprioceptionEvent]:
        if suppress:
            self._suppressed_until = now + self._settle_s
        if (
            present is None
            or len(present) < 2
            or len(commanded) < 2
            or now < self._suppressed_until
        ):
            self._press_start = [None, None]
            return []

        events: list[ProprioceptionEvent] = []
        names = ("antenna_left", "antenna_right")
        for idx, kind in enumerate(names):
            err = abs(float(present[idx]) - float(commanded[idx]))
            if err >= self._threshold:
                if self._press_start[idx] is None:
                    self._press_start[idx] = now
                elif (
                    not self._latched[idx]
                    and now >= self._cooldown_until[idx]
                    and (now - self._press_start[idx]) >= self._hold_s
                ):
                    self._latched[idx] = True
                    self._cooldown_until[idx] = now + self._cooldown_s
                    events.append(
                        ProprioceptionEvent(kind=kind, timestamp=now, detail=f"{err:.2f}")
                    )
            else:
                self._press_start[idx] = None
                self._latched[idx] = False
        return events


class ImuShockDetector:
    """Detect robot pickup or physical shaking via IMU acceleration and gyro spikes."""

    GRAVITY = 9.81

    def __init__(
        self,
        *,
        accel_dev_m_s2: float = 4.0,
        gyro_rad_s: float = 2.2,
        hold_s: float = 0.08,
        cooldown_s: float = 1.2,
    ) -> None:
        self._accel_dev = accel_dev_m_s2
        self._gyro_rad_s = gyro_rad_s
        self._hold_s = hold_s
        self._cooldown_s = cooldown_s
        self._spike_start: float | None = None
        self._cooldown_until = -1e9

    def process(self, imu: Mapping[str, Any] | None, now: float) -> ProprioceptionEvent | None:
        if not isinstance(imu, Mapping):
            self._spike_start = None
            return None
        accel = imu.get("accelerometer")
        gyro = imu.get("gyroscope")
        if not isinstance(accel, Sequence) or len(accel) < 3:
            return None
        if not isinstance(gyro, Sequence) or len(gyro) < 3:
            return None

        a_norm = math.sqrt(sum(float(v) * float(v) for v in accel[:3]))
        g_norm = math.sqrt(sum(float(v) * float(v) for v in gyro[:3]))
        a_dev = abs(a_norm - self.GRAVITY)

        if a_dev >= self._accel_dev or g_norm >= self._gyro_rad_s:
            if self._spike_start is None:
                self._spike_start = now
            elif now >= self._cooldown_until and (now - self._spike_start) >= self._hold_s:
                self._cooldown_until = now + self._cooldown_s
                self._spike_start = None
                return ProprioceptionEvent(
                    kind="imu_shock",
                    timestamp=now,
                    detail=f"a_dev={a_dev:.2f},gyro={g_norm:.2f}",
                )
        else:
            self._spike_start = None
        return None


class FacePresenceTracker:
    """Hysteresis tracker for daemon-observed face enter and leave transitions."""

    def __init__(self, *, enter_s: float = 0.40, leave_s: float = 2.50) -> None:
        self._enter_s = enter_s
        self._leave_s = leave_s
        self._present = False
        self._seen_since: float | None = None
        self._missing_since: float | None = None
        self.latest_face: Any | None = None

    @property
    def present(self) -> bool:
        return self._present

    def process(self, face: Any | None, now: float) -> ProprioceptionEvent | None:
        self.latest_face = face
        detected = bool(face is not None and getattr(face, "detected", False))
        if detected:
            self._missing_since = None
            if not self._present:
                if self._seen_since is None:
                    self._seen_since = now
                elif (now - self._seen_since) >= self._enter_s:
                    self._present = True
                    return ProprioceptionEvent(kind="face_enter", timestamp=now)
        else:
            self._seen_since = None
            if self._present:
                if self._missing_since is None:
                    self._missing_since = now
                elif (now - self._missing_since) >= self._leave_s:
                    self._present = False
                    return ProprioceptionEvent(kind="face_leave", timestamp=now)
        return None
