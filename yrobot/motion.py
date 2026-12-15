"""Sound-source tracking and the single motion owner.

Design rules that keep motion lifelike:

* exactly one thread commands the robot (``Choreographer``, 50 Hz
  ``set_target``) — every pose is the sum of smooth, phase-shifted
  oscillators plus a critically damped turn toward the speaker, so nothing
  ever steps or fights;
* speech articulation is delegated to the SDK's ``enable_wobbling()``
  (daemon-side, PTS-synced to the actual speaker output) and body rotation
  follows the measured world head yaw outside a small head-only deadband;
* the XVF3800 DoA angle (0 = left, π/2 = front/back-ambiguous, π = right,
  head-relative) is sampled only after VAD *and* echo rejection confirm the
  user. The firmware speech flag supplies confidence rather than the gate,
  and the physical daemon pose transforms samples into the world frame.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections.abc import Callable

import numpy as np

from yrobot.gesture import GestureClip, GestureOffset, add_offsets, scale_offset

logger = logging.getLogger(__name__)

IDLE, LISTEN, SPEAK, MUTED = "idle", "listen", "speak", "muted"


def head_yaw_of(pose: np.ndarray) -> float:
    """Extract world yaw from a 4x4 head pose."""
    return math.atan2(pose[1, 0], pose[0, 0])


def rpy_pose(
    roll: float,
    pitch: float,
    yaw: float,
    z: float,
    x: float = 0.0,
    y: float = 0.0,
) -> np.ndarray:
    """Build a 4x4 head pose from roll/pitch/yaw (rad) and translation offsets (m)."""
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll), math.sin(roll), math.cos(pitch),
        math.sin(pitch), math.cos(yaw), math.sin(yaw),
    )  # fmt: skip
    pose = np.eye(4)
    pose[:3, :3] = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    pose[0, 3] = x
    pose[1, 3] = y
    pose[2, 3] = z
    return pose


def doa_to_yaw_delta(angle: float) -> float:
    """Map an XVF3800 DoA angle to a head-relative yaw turn (assume front)."""
    return math.pi / 2 - angle


class SoundCompass(threading.Thread):
    """Polls DoA at 12 Hz and publishes stable world-frame gaze targets."""

    RATE_HZ = 12
    WINDOW_S = 1.0
    MIN_CONFIDENCE = 3.0
    DEADBAND_RAD = 0.12  # ≈7°: don't chase noise around the current gaze

    def __init__(
        self,
        media,
        current_head_yaw: Callable[[], float],
        user_active: Callable[[], bool],
        on_target: Callable[[float], None],
        *,
        tracked_face: Callable[[], object | None] | None = None,
    ) -> None:
        super().__init__(name="yrobot-doa", daemon=True)
        self._media = media
        self._head_yaw = current_head_yaw
        self._user_active = user_active
        self._on_target = on_target
        self._tracked_face = tracked_face
        self._halt = threading.Event()

    def close(self) -> None:
        self._halt.set()

    def run(self) -> None:
        samples: list[tuple[float, float, float]] = []  # (time, world yaw, confidence)
        failures = 0
        while not self._halt.wait(1 / self.RATE_HZ):
            if not self._user_active():
                samples.clear()
                continue
            try:
                # The XVF3800 control interface shares the USB bus with the
                # daemon and throws transient I/O errors under contention —
                # they must never kill this thread, only slow it down.
                reading = self._media.get_DoA()
                failures = 0
            except Exception as exc:  # noqa: BLE001
                failures += 1
                if failures in (1, 10):
                    logger.warning("DoA read failed (%s); backing off", exc)
                if self._halt.wait(min(0.2 * failures, 5.0)):
                    return
                continue
            if reading is None:
                continue
            angle, device_speech = reading
            now = time.monotonic()
            try:
                head_yaw = self._head_yaw()
                yaw = head_yaw + doa_to_yaw_delta(angle)
            except Exception:  # daemon read hiccup: skip this sample
                continue
            # The firmware flag is pre-AEC and cannot establish "user", but
            # once the post-echo application gate is open it is useful as a
            # confidence boost: two device-confirmed samples react faster,
            # while three software-confirmed samples still work during
            # XVF double-talk suppression.
            face = self._tracked_face() if self._tracked_face is not None else None
            if (
                face is not None
                and getattr(face, "detected", False)
                and not device_speech
                and abs(_wrap(yaw - head_yaw)) > math.radians(100)
            ):
                # XVF3800 DoA has 180 deg front/back ambiguity; ignore low-confidence
                # rear outliers while a speaker's face is tracked in front.
                continue
            confidence = 2.0 if device_speech else 1.0
            samples.append((now, yaw, confidence))
            samples = [(t, y, w) for t, y, w in samples if now - t <= self.WINDOW_S]
            if sum(w for _, _, w in samples) < self.MIN_CONFIDENCE:
                continue
            target = weighted_circular_mean([(y, w) for _, y, w in samples])
            if abs(_wrap(target - head_yaw)) > self.DEADBAND_RAD:
                self._on_target(target)


def weighted_circular_mean(samples: list[tuple[float, float]]) -> float:
    """Circular mean for ``(angle, positive weight)`` samples."""
    total = sum(weight for _, weight in samples)
    if total <= 0:
        raise ValueError("circular weights must sum to a positive value")
    return math.atan2(
        sum(math.sin(angle) * weight for angle, weight in samples) / total,
        sum(math.cos(angle) * weight for angle, weight in samples) / total,
    )


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class GazeSpring:
    """Critically damped 2nd-order tracker: fast, smooth, never overshoots."""

    def __init__(self, omega: float = 6.0, max_vel: float = 3.0) -> None:
        self._omega = omega
        self._max_vel = max_vel
        self.pos = 0.0
        self.vel = 0.0
        self.target = 0.0

    def step(self, dt: float, freeze: float = 0.0) -> float:
        """Advance by ``dt``. ``freeze`` in [0, 1] brakes smoothly to a stop
        (drive scaled out, velocity exponentially damped) — used while the
        robot holds still, so mid-turn motion never stops with a jerk."""
        acc = self._omega * self._omega * (self.target - self.pos) - 2 * self._omega * self.vel
        self.vel += acc * (1.0 - freeze) * dt
        self.vel = max(-self._max_vel, min(self._max_vel, self.vel)) * (1.0 - 0.6 * freeze)
        self.pos += self.vel * dt
        return self.pos


class Choreographer(threading.Thread):
    """The one and only writer of robot pose, ticking at 50 Hz.

    Layers, all continuous in position and velocity:
      breathing (slow multi-phase sway) + idle saccades (held glances)
      + conversation posture (listening lean / speaking lift)
      + gaze spring toward the current speaker.
    """

    RATE_HZ = 50
    YAW_LIMIT = 2.4  # rad, stay inside the ±160° body envelope
    MAX_PITCH_ROLL = 0.65  # rad, physical Stewart platform tilt limit
    MAX_HEAD_BODY_DELTA = 1.05  # rad, neck/cable yaw separation limit
    MAX_X_M = 0.035
    MAX_Y_M = 0.035
    Z_MIN_M = -0.035
    Z_MAX_M = 0.022  # neutral Stewart IK ceiling is +0.024 m
    GESTURE_CANCEL_FADE_S = 0.12
    BODY_RELEASE_FREEZE = 0.65
    # Keep breathing, speech wobble and the largest idle saccade head-only.
    # Once a sustained gaze clears this threshold, the slower body spring
    # catches up until the head is nearly parallel again.
    BODY_FOLLOW_ENGAGE_RAD = 0.30
    BODY_FOLLOW_RELEASE_RAD = 0.08
    ANTENNA_NEUTRAL = 0.17
    ANTENNA_MUTED = -0.75

    def __init__(
        self,
        mini,
        *,
        speech_energy: Callable[[float], float] | None = None,
        wobbling_active: bool = False,
        tracked_face: Callable[[], object | None] | None = None,
        head_tracking_weight: float = 0.4,
    ) -> None:
        super().__init__(name="yrobot-motion", daemon=True)
        self._mini = mini
        self._speech_energy = speech_energy
        self._wobbling_active = wobbling_active
        self._tracked_face = tracked_face
        self._head_tracking_weight = head_tracking_weight
        self._halt = threading.Event()
        self._mode = IDLE
        self._mode_blend = {IDLE: 1.0, LISTEN: 0.0, SPEAK: 0.0, MUTED: 0.0}
        self._gaze = GazeSpring()
        self._gaze_target_set = False
        self._body_yaw = GazeSpring(omega=3.0, max_vel=0.8)
        self._pose_initialized = False
        self._body_following = False
        self._last_voice_at = -1e9
        self._saccade_yaw = GazeSpring(omega=10.0, max_vel=1.2)
        self._saccade_pitch = GazeSpring(omega=10.0, max_vel=0.8)
        self._next_saccade_at = 0.0
        self._antennas = np.array([self.ANTENNA_NEUTRAL, self.ANTENNA_NEUTRAL])
        self._gesture_lock = threading.Lock()
        self._active_gesture: tuple[GestureClip, float] | None = None
        self._fading_gesture: tuple[GestureOffset, float, float] | None = None
        self._gesture_body_yaw = 0.0
        self._pause_until = -1e9
        self._angular_speed = 0.0

    # -- thread-safe inputs -------------------------------------------------

    def set_mode(self, mode: str) -> None:
        self._mode = mode

    def pause_motion(self, duration_s: float, now: float | None = None) -> None:
        """Temporarily brake active motion (for example during physical handling)."""
        ts = time.monotonic() if now is None else now
        self._pause_until = max(self._pause_until, ts + max(0.0, duration_s))
        self.cancel_gesture(ts)

    def is_still(self, threshold_rad_s: float = 0.15) -> bool:
        """Whether head and body angular velocity are low enough for crisp capture."""
        return self._angular_speed < threshold_rad_s

    def has_active_gesture(self) -> bool:
        """Whether a gesture clip or cancel fade is currently driving the robot."""
        with self._gesture_lock:
            return self._active_gesture is not None or self._fading_gesture is not None

    def commanded_antennas(self) -> tuple[float, float]:
        """Latest commanded antenna angles (rad)."""
        return (float(self._antennas[0]), float(self._antennas[1]))

    def set_gaze_target(self, world_yaw: float, now: float | None = None) -> None:
        self._gaze.target = max(-self.YAW_LIMIT, min(self.YAW_LIMIT, _wrap(world_yaw)))
        self._gaze_target_set = True
        self._last_voice_at = time.monotonic() if now is None else now

    def current_yaw(self) -> float:
        return self._gaze.pos

    def trigger_gesture(self, clip: GestureClip, now: float | None = None) -> None:
        """Start ``clip`` smoothly, cross-fading out any active gesture over 0.12 s."""
        ts = time.monotonic() if now is None else now
        with self._gesture_lock:
            current = self._eval_gesture_locked(ts)
            if self._is_nonzero_offset(current):
                self._fading_gesture = (current, ts, ts + self.GESTURE_CANCEL_FADE_S)
            else:
                self._fading_gesture = None
            self._active_gesture = (clip, ts)

    def cancel_gesture(self, now: float | None = None) -> None:
        """Smoothly fade out the active gesture over 0.12 s."""
        ts = time.monotonic() if now is None else now
        with self._gesture_lock:
            current = self._eval_gesture_locked(ts)
            self._active_gesture = None
            if self._is_nonzero_offset(current):
                self._fading_gesture = (current, ts, ts + self.GESTURE_CANCEL_FADE_S)
            else:
                self._fading_gesture = None

    def close(self) -> None:
        self._halt.set()

    # -- 50 Hz loop -----------------------------------------------------------

    def run(self) -> None:
        try:
            self._mini.set_automatic_body_yaw(False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("automatic body yaw configuration unavailable: %s", exc)
        self._initialize_pose()
        dt = 1 / self.RATE_HZ
        t0 = time.monotonic()
        next_tick = t0
        while not self._halt.is_set():
            now = time.monotonic()
            t = now - t0
            self._blend_modes(dt)
            pose, antennas = self._compose(t, now, dt)
            body_yaw = self._body_yaw_for(pose, dt)
            pose = self._clamp_pose_to_body(pose, body_yaw)
            try:
                self._mini.set_target(head=pose, antennas=antennas, body_yaw=body_yaw)
            except Exception as exc:  # noqa: BLE001
                logger.debug("set_target dropped: %s", exc)
            next_tick += dt
            sleep = next_tick - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_tick = time.monotonic()  # never try to catch up with a jump

    def _initialize_pose(self) -> None:
        """Seed body and head gaze springs from physical poses so startup never snaps."""
        if self._pose_initialized:
            return
        body_yaw = 0.0
        try:
            head_joints, _ = self._mini.get_current_joint_positions()
            body_yaw = float(head_joints[0])
        except Exception:  # daemon read hiccup or a minimal test double
            pass
        body_yaw = max(-self.YAW_LIMIT, min(self.YAW_LIMIT, body_yaw))
        self._body_yaw.pos = body_yaw
        self._body_yaw.target = body_yaw

        head_yaw = body_yaw
        try:
            physical_pose = np.asarray(self._mini.get_current_head_pose(), dtype=float)
            if physical_pose.shape != (4, 4):
                raise ValueError(f"unexpected head pose shape: {physical_pose.shape}")
            head_yaw = head_yaw_of(physical_pose)
        except Exception:
            head_yaw = body_yaw
        head_yaw = max(-self.YAW_LIMIT, min(self.YAW_LIMIT, _wrap(head_yaw)))
        self._gaze.pos = head_yaw
        if not self._gaze_target_set:
            self._gaze.target = head_yaw
        self._pose_initialized = True

    def _body_yaw_for(self, commanded_pose: np.ndarray, dt: float) -> float:
        """Follow physical head yaw without making the body copy small gestures.

        Daemon-side face tracking and speech wobble are composed after our head
        target, so the commanded pose alone is not the head's final direction.
        Reading the daemon's cached physical pose keeps the body aligned with
        all motion layers. The commanded pose is a safe fallback during a
        transient pose-read failure.
        """
        self._initialize_pose()
        try:
            physical_pose = np.asarray(self._mini.get_current_head_pose(), dtype=float)
            if physical_pose.shape != (4, 4):
                raise ValueError(f"unexpected head pose shape: {physical_pose.shape}")
            head_yaw = head_yaw_of(physical_pose)
        except Exception:  # daemon read hiccup: follow our own target for this tick
            head_yaw = head_yaw_of(commanded_pose)

        delta = _wrap(head_yaw - self._body_yaw.pos)
        engage_rad = self.BODY_FOLLOW_ENGAGE_RAD
        if self._tracked_face is not None and 0.0 < self._head_tracking_weight < 1.0:
            face = self._tracked_face()
            if face is not None and getattr(face, "detected", False):
                engage_rad = self.BODY_FOLLOW_ENGAGE_RAD * max(0.45, self._head_tracking_weight)
        if not self._body_following and abs(delta) >= engage_rad:
            self._body_following = True

        if self._body_following and abs(delta) > self.BODY_FOLLOW_RELEASE_RAD:
            target = self._body_yaw.pos + delta
            self._body_yaw.target = max(-self.YAW_LIMIT, min(self.YAW_LIMIT, target))
            freeze = 0.0
        else:
            self._body_following = False
            self._body_yaw.target = self._body_yaw.pos
            freeze = self.BODY_RELEASE_FREEZE

        base_body_yaw = self._body_yaw.step(dt, freeze=freeze)
        return max(-self.YAW_LIMIT, min(self.YAW_LIMIT, base_body_yaw + self._gesture_body_yaw))

    def _blend_modes(self, dt: float) -> None:
        """Cross-fade posture weights (~250 ms) so mode flips never step."""
        rate = dt / 0.25
        for mode in self._mode_blend:
            goal = 1.0 if mode == self._mode else 0.0
            blend = self._mode_blend[mode]
            self._mode_blend[mode] = blend + max(-rate, min(rate, goal - blend))

    @staticmethod
    def _is_nonzero_offset(offset: GestureOffset) -> bool:
        return any(
            abs(v) > 1e-7
            for v in (
                offset.roll,
                offset.pitch,
                offset.yaw,
                offset.z,
                offset.antennas[0],
                offset.antennas[1],
                offset.body_yaw,
                offset.x,
                offset.y,
            )
        )

    def _eval_gesture_locked(self, now: float) -> GestureOffset:
        total = GestureOffset()
        if self._fading_gesture is not None:
            snap, fade_start, fade_until = self._fading_gesture
            if now < fade_until and fade_until > fade_start:
                u = max(0.0, (now - fade_start) / (fade_until - fade_start))
                w = 0.5 * (1.0 + math.cos(math.pi * u))
                total = add_offsets(total, scale_offset(snap, w))
            else:
                self._fading_gesture = None
        if self._active_gesture is not None:
            clip, started_at = self._active_gesture
            elapsed = now - started_at
            if elapsed >= clip.duration:
                self._active_gesture = None
            elif elapsed > 0.0:
                total = add_offsets(total, clip.evaluate(elapsed))
        return total

    def _prosody_scale(self, now: float) -> float:
        if self._speech_energy is None:
            return 1.0
        try:
            energy = float(self._speech_energy(now))
        except Exception:  # noqa: BLE001
            return 1.0
        if not math.isfinite(energy):
            return 1.0
        energy = max(0.0, min(1.0, energy))
        return 0.25 + 0.75 * energy

    def _clamp_head_yaw(self, yaw: float, body_yaw: float) -> float:
        delta = max(-self.MAX_HEAD_BODY_DELTA, min(self.MAX_HEAD_BODY_DELTA, yaw - body_yaw))
        return max(-self.YAW_LIMIT, min(self.YAW_LIMIT, body_yaw + delta))

    def _clamp_pose_to_body(self, pose: np.ndarray, body_yaw: float) -> np.ndarray:
        raw_yaw = head_yaw_of(pose)
        clamped_yaw = self._clamp_head_yaw(raw_yaw, body_yaw)
        diff = clamped_yaw - raw_yaw
        if abs(diff) <= 1e-9:
            return pose
        cd, sd = math.cos(diff), math.sin(diff)
        rot_z = np.array([[cd, -sd, 0.0], [sd, cd, 0.0], [0.0, 0.0, 1.0]])
        adjusted = pose.copy()
        adjusted[:3, :3] = rot_z @ pose[:3, :3]
        return adjusted

    def _compose(self, t: float, now: float, dt: float) -> tuple[np.ndarray, list[float]]:
        idle, listen, speak, muted = (self._mode_blend[m] for m in (IDLE, LISTEN, SPEAK, MUTED))
        paused = now < self._pause_until

        # Breathing — quieter while listening or muted, fuller when idle.
        amp = (0.5 + 0.5 * idle) * (1.0 - 0.7 * muted)
        z = 0.004 * amp * math.sin(2 * math.pi * 0.16 * t)
        pitch = 0.020 * amp * math.sin(2 * math.pi * 0.16 * t + 0.9)
        roll = 0.012 * amp * math.sin(2 * math.pi * 0.11 * t + 2.1)

        # Idle saccades: brief held glances, walked back when engaged or muted.
        if not paused and idle > 0.8 and muted < 0.2 and now >= self._next_saccade_at:
            self._next_saccade_at = now + random.uniform(4.0, 9.0)
            self._saccade_yaw.target = random.uniform(-0.25, 0.25)
            self._saccade_pitch.target = random.uniform(-0.10, 0.12)
        elif idle < 0.5 or muted >= 0.2 or paused:
            self._saccade_yaw.target = 0.0
            self._saccade_pitch.target = 0.0
        sac_yaw = self._saccade_yaw.step(dt, freeze=1.0 if paused else 0.0) * idle * (1.0 - muted)
        sac_pitch = (
            self._saccade_pitch.step(dt, freeze=1.0 if paused else 0.0) * idle * (1.0 - muted)
        )

        # Conversation posture + speech prosody micro-emphasis.
        prosody = self._prosody_scale(now) if speak > 0.0 else 1.0
        pitch += 0.06 * listen - 0.03 * speak + 0.12 * muted
        if not self._wobbling_active:
            pitch += -0.025 * speak * prosody * math.sin(2 * math.pi * 2.6 * t)
        roll += 0.05 * listen * math.sin(2 * math.pi * 0.05 * t)  # curious tilt

        # After long silence, drift the gaze home.
        if now - self._last_voice_at > 45.0:
            self._gaze.target *= 0.999

        with self._gesture_lock:
            gesture = GestureOffset() if paused else self._eval_gesture_locked(now)
            gesture_active = not paused and (
                self._active_gesture is not None or self._fading_gesture is not None
            )
        self._gesture_body_yaw = gesture.body_yaw

        yaw = self._gaze.step(dt, freeze=1.0 if paused else 0.0) + sac_yaw + gesture.yaw
        roll = max(-self.MAX_PITCH_ROLL, min(self.MAX_PITCH_ROLL, roll + gesture.roll))
        pitch = max(
            -self.MAX_PITCH_ROLL,
            min(self.MAX_PITCH_ROLL, pitch + sac_pitch + gesture.pitch),
        )
        x = max(-self.MAX_X_M, min(self.MAX_X_M, gesture.x))
        y = max(-self.MAX_Y_M, min(self.MAX_Y_M, gesture.y))
        z = max(self.Z_MIN_M, min(self.Z_MAX_M, z + gesture.z))
        ref_body_yaw = max(
            -self.YAW_LIMIT, min(self.YAW_LIMIT, self._body_yaw.pos + gesture.body_yaw)
        )
        yaw = self._clamp_head_yaw(yaw, ref_body_yaw)
        pose = rpy_pose(roll, pitch, yaw, z, x=x, y=y)

        self._angular_speed = (
            abs(self._gaze.vel)
            + abs(self._saccade_yaw.vel)
            + abs(self._saccade_pitch.vel)
            + abs(self._body_yaw.vel)
            + (0.4 if gesture_active else 0.0)
        )

        # Antennas: perked on listen, prosody dance on speak, folded down when muted.
        if not paused:
            base_target = self.ANTENNA_NEUTRAL * (1.0 - 0.6 * listen)
            target = base_target * (1.0 - muted) + self.ANTENNA_MUTED * muted
            sway = (
                0.05 * idle * math.sin(2 * math.pi * 0.3 * t)
                + 0.10 * speak * prosody * math.sin(2 * math.pi * 1.4 * t)
            ) * (1.0 - muted)
            goal = np.array(
                [target + sway + gesture.antennas[0], target - sway + gesture.antennas[1]]
            )
            self._antennas += (goal - self._antennas) * min(dt / 0.12, 1.0)
        return pose, [float(self._antennas[0]), float(self._antennas[1])]
