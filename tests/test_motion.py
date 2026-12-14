"""Unit tests for DoA mapping and motion primitives (no hardware)."""

import math
import time

import numpy as np

from yrobot.gesture import GESTURE_CATALOG, GestureClip, GestureOffset
from yrobot.motion import (
    SPEAK,
    Choreographer,
    GazeSpring,
    SoundCompass,
    doa_to_yaw_delta,
    head_yaw_of,
    rpy_pose,
    weighted_circular_mean,
)


def test_doa_angle_convention():
    # XVF3800: 0 = left, pi/2 = front, pi = right (head-relative).
    assert math.isclose(doa_to_yaw_delta(0.0), math.pi / 2)  # turn left
    assert math.isclose(doa_to_yaw_delta(math.pi), -math.pi / 2)  # turn right
    assert math.isclose(doa_to_yaw_delta(math.pi / 2), 0.0)  # already facing


def test_weighted_circular_mean_handles_wraparound():
    mean = weighted_circular_mean([(math.pi - 0.1, 1.0), (-math.pi + 0.1, 1.0)])
    assert math.isclose(abs(mean), math.pi, abs_tol=1e-6)


def test_weighted_circular_mean_prioritizes_device_confirmed_samples():
    mean = weighted_circular_mean([(0.0, 2.0), (math.pi / 2, 1.0)])
    assert 0.0 < mean < math.pi / 4


def test_rpy_pose_yaw_roundtrip():
    for yaw in (-1.2, 0.0, 0.7, 2.0):
        assert math.isclose(head_yaw_of(rpy_pose(0.05, -0.1, yaw, 0.002)), yaw, abs_tol=1e-9)


def test_rpy_pose_shape_and_z():
    pose = rpy_pose(0.0, 0.0, 0.0, 0.004)
    assert pose.shape == (4, 4)
    assert np.allclose(pose[:3, :3], np.eye(3))
    assert pose[2, 3] == 0.004


def test_gaze_spring_converges_without_overshoot():
    spring = GazeSpring()
    spring.target = 1.0
    peak = 0.0
    for _ in range(500):  # 10 s at 50 Hz
        peak = max(peak, spring.step(0.02))
    assert peak <= 1.0 + 1e-6
    assert math.isclose(spring.pos, 1.0, abs_tol=0.01)


def test_gaze_spring_velocity_clamp():
    spring = GazeSpring(max_vel=1.0)
    spring.target = 100.0
    spring.step(0.02)
    assert abs(spring.vel) <= 1.0


def test_sound_compass_survives_usb_errors():
    # XVF3800 control reads throw transient USB I/O errors under bus
    # contention; the thread must back off, not die (hardware 2026-07-24).
    class FlakyMedia:
        def get_DoA(self):
            raise OSError(5, "Input/Output Error")

    compass = SoundCompass(
        FlakyMedia(),
        current_head_yaw=lambda: 0.0,
        user_active=lambda: True,
        on_target=lambda yaw: None,
    )
    compass.start()
    time.sleep(0.5)
    try:
        assert compass.is_alive()  # backed off instead of crashing
    finally:
        compass.close()
        compass.join(timeout=2)
    assert not compass.is_alive()


def test_gaze_spring_freeze_brakes_smoothly_and_holds():
    spring = GazeSpring()
    spring.target = 2.0
    for _ in range(10):
        spring.step(0.02)  # mid-turn
    assert abs(spring.vel) > 0.1
    for _ in range(25):
        spring.step(0.02, freeze=1.0)  # 0.5 s of hold-still
    assert abs(spring.vel) < 0.01  # braked, no jerk, no drive
    held = spring.pos
    spring.step(0.02, freeze=1.0)
    assert abs(spring.pos - held) < 1e-3


def test_idle_saccade_target_is_trajectory_limited(monkeypatch):
    class FakeMini:
        pass

    choreo = Choreographer(FakeMini())

    def upper_bound(low, high):
        return high

    monkeypatch.setattr("yrobot.motion.random.uniform", upper_bound)
    pose, _ = choreo._compose(t=0.0, now=1.0, dt=0.02)
    yaw = head_yaw_of(pose)
    # The random target is +0.25 rad, but it must not appear in one 20 ms tick.
    assert 0.0 < yaw < 0.03


class PoseMini:
    def __init__(self, *, head_yaw: float, body_yaw: float = 0.0) -> None:
        self.head_pose = rpy_pose(0.0, 0.0, head_yaw, 0.0)
        self.body_yaw = body_yaw

    def get_current_head_pose(self):
        return self.head_pose

    def get_current_joint_positions(self):
        return [self.body_yaw, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0]


def test_body_follower_ignores_head_only_idle_saccades():
    choreo = Choreographer(PoseMini(head_yaw=0.25))
    commanded = rpy_pose(0.0, 0.0, 0.25, 0.0)

    for _ in range(200):
        body_yaw = choreo._body_yaw_for(commanded, 0.02)

    assert math.isclose(body_yaw, 0.0, abs_tol=1e-9)


def test_body_follower_catches_up_to_sustained_physical_head_yaw():
    choreo = Choreographer(PoseMini(head_yaw=0.8))
    commanded = rpy_pose(0.0, 0.0, 0.0, 0.0)

    samples = [choreo._body_yaw_for(commanded, 0.02) for _ in range(300)]

    assert samples[0] > 0.0
    assert all(a <= b for a, b in zip(samples, samples[1:], strict=False))
    assert 0.70 < samples[-1] < 0.81


def test_body_follower_starts_from_present_body_yaw():
    choreo = Choreographer(PoseMini(head_yaw=0.4, body_yaw=0.4))

    body_yaw = choreo._body_yaw_for(rpy_pose(0.0, 0.0, 0.4, 0.0), 0.02)

    assert math.isclose(body_yaw, 0.4, abs_tol=1e-9)


def test_dead_hold_still_methods_removed():
    assert not hasattr(Choreographer, "hold_still")
    assert not hasattr(Choreographer, "release_still")
    choreo = Choreographer(PoseMini(head_yaw=0.0))
    assert not hasattr(choreo, "_still_until")
    assert not hasattr(choreo, "_still")


def test_choreographer_run_disables_automatic_body_yaw():
    class RecordingMini(PoseMini):
        def __init__(self) -> None:
            super().__init__(head_yaw=0.3, body_yaw=0.1)
            self.auto_body_yaw_calls: list[bool] = []
            self.targets: list[tuple[np.ndarray, list[float], float]] = []

        def set_automatic_body_yaw(self, enabled: bool) -> None:
            self.auto_body_yaw_calls.append(enabled)

        def set_target(self, *, head, antennas, body_yaw) -> None:
            self.targets.append((head, antennas, body_yaw))
            if len(self.targets) >= 2:
                choreo.close()

    mini = RecordingMini()
    choreo = Choreographer(mini)
    choreo.start()
    choreo.join(timeout=2.0)

    assert mini.auto_body_yaw_calls == [False]
    assert len(mini.targets) >= 1
    first_head, _, first_body = mini.targets[0]
    # Startup pose initialization prevents snapping to 0.0 on the first tick.
    assert abs(head_yaw_of(first_head) - 0.3) < 0.05
    assert abs(first_body - 0.1) < 0.05


def test_initialize_pose_seeds_head_and_body_and_falls_back_on_error():
    choreo = Choreographer(PoseMini(head_yaw=0.65, body_yaw=0.25))
    choreo._initialize_pose()
    assert math.isclose(choreo._body_yaw.pos, 0.25, abs_tol=1e-9)
    assert math.isclose(choreo._body_yaw.target, 0.25, abs_tol=1e-9)
    assert math.isclose(choreo._gaze.pos, 0.65, abs_tol=1e-9)
    assert math.isclose(choreo._gaze.target, 0.65, abs_tol=1e-9)

    class BrokenHeadMini(PoseMini):
        def get_current_head_pose(self):
            raise RuntimeError("pose unavailable")

    choreo_fallback = Choreographer(BrokenHeadMini(head_yaw=0.9, body_yaw=0.35))
    choreo_fallback._initialize_pose()
    assert math.isclose(choreo_fallback._body_yaw.pos, 0.35, abs_tol=1e-9)
    assert math.isclose(choreo_fallback._gaze.pos, 0.35, abs_tol=1e-9)
    assert math.isclose(choreo_fallback._gaze.target, 0.35, abs_tol=1e-9)


def test_body_follower_brakes_smoothly_on_deadband_release():
    mini = PoseMini(head_yaw=0.6, body_yaw=0.0)
    choreo = Choreographer(mini)
    commanded = rpy_pose(0.0, 0.0, 0.6, 0.0)

    # Accelerate body toward 0.6 rad until it enters the release deadband.
    for _ in range(100):
        choreo._body_yaw_for(commanded, 0.02)
        if not choreo._body_following and choreo._body_yaw.pos > 0.4:
            break

    # Once released, residual velocity decays smoothly without overshooting head_yaw.
    release_vel = abs(choreo._body_yaw.vel)
    after = [choreo._body_yaw_for(commanded, 0.02) for _ in range(15)]
    assert abs(choreo._body_yaw.vel) <= release_vel * 0.1
    assert all(pos <= 0.6 for pos in after)


def test_gesture_overlay_cancel_and_preemption_fade():
    choreo = Choreographer(PoseMini(head_yaw=0.0, body_yaw=0.0))
    choreo._next_saccade_at = 100.0  # keep idle saccades deterministic for this test
    hold = GestureClip(
        name="hold_yaw",
        duration=2.0,
        priority=50,
        fn=lambda _t: GestureOffset(yaw=0.4, body_yaw=0.15, antennas=(0.3, -0.3)),
    )
    choreo.trigger_gesture(hold, now=0.0)

    pose_start, _ = choreo._compose(t=0.0, now=0.0, dt=0.02)
    assert abs(head_yaw_of(pose_start)) < 0.03

    # Active at plateau (t=0.5).
    pose_mid, _ = choreo._compose(t=0.5, now=0.5, dt=0.02)
    body_mid = choreo._body_yaw_for(pose_mid, 0.02)
    assert head_yaw_of(pose_mid) > 0.35
    assert math.isclose(body_mid, 0.15, abs_tol=1e-3)

    # Cancel at t=0.5: immediate value stays continuous, then fades to zero over 0.12 s.
    choreo.cancel_gesture(now=0.5)
    pose_cancel0, _ = choreo._compose(t=0.5, now=0.5, dt=0.02)
    assert abs(head_yaw_of(pose_cancel0) - head_yaw_of(pose_mid)) < 0.03

    pose_faded, _ = choreo._compose(t=0.63, now=0.63, dt=0.02)
    body_faded = choreo._body_yaw_for(pose_faded, 0.02)
    assert abs(head_yaw_of(pose_faded)) < 0.05
    assert abs(body_faded) < 1e-3

    # Preemption cross-fades cleanly without step discontinuity.
    choreo.trigger_gesture(hold, now=1.0)
    pose_before, _ = choreo._compose(t=1.5, now=1.5, dt=0.02)
    choreo.trigger_gesture(GESTURE_CATALOG["look_right"], now=1.5)
    pose_at_preempt, _ = choreo._compose(t=1.5, now=1.5, dt=0.02)
    assert abs(head_yaw_of(pose_at_preempt) - head_yaw_of(pose_before)) < 0.03


def test_speech_prosody_modulates_speak_antennas_and_pitch():
    def run_speak(energy: float):
        choreo = Choreographer(PoseMini(head_yaw=0.0), speech_energy=lambda _now: energy)
        choreo.set_mode(SPEAK)
        for step in range(25):
            choreo._blend_modes(0.02)
            pose, ants = choreo._compose(t=step * 0.02 + 0.1, now=step * 0.02 + 0.1, dt=0.02)
        return pose, ants

    pose_quiet, ants_quiet = run_speak(0.0)
    pose_loud, ants_loud = run_speak(1.0)

    # Loud speech drives stronger asymmetric antenna swing than quiet speech.
    spread_quiet = abs(ants_quiet[0] - ants_quiet[1])
    spread_loud = abs(ants_loud[0] - ants_loud[1])
    assert spread_loud > spread_quiet * 2.0
    # Pitch differs due to speech prosody micro-emphasis.
    assert not math.isclose(pose_loud[2, 0], pose_quiet[2, 0], abs_tol=1e-4)


def test_safety_bounds_clamp_pitch_roll_and_head_body_delta():
    choreo = Choreographer(PoseMini(head_yaw=0.0, body_yaw=0.0))
    choreo._initialize_pose()
    choreo._gaze.pos = 2.0
    choreo._gaze.target = 2.0

    extreme = GestureClip(
        name="extreme",
        duration=2.0,
        priority=99,
        fn=lambda _t: GestureOffset(roll=1.5, pitch=-1.5, yaw=1.8),
    )
    choreo.trigger_gesture(extreme, now=0.0)
    pose, _ = choreo._compose(t=0.5, now=0.5, dt=0.02)

    pitch = math.asin(max(-1.0, min(1.0, -float(pose[2, 0]))))
    roll = math.atan2(float(pose[2, 1]), float(pose[2, 2]))
    yaw = head_yaw_of(pose)

    assert abs(roll) <= Choreographer.MAX_PITCH_ROLL + 1e-9
    assert abs(pitch) <= Choreographer.MAX_PITCH_ROLL + 1e-9
    assert abs(yaw) <= Choreographer.YAW_LIMIT + 1e-9
    assert abs(yaw - choreo._body_yaw.pos) <= Choreographer.MAX_HEAD_BODY_DELTA + 1e-9
