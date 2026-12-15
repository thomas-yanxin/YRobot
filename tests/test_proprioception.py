"""Unit tests for physical proprioception detectors (antennas, IMU, face presence)."""

from types import SimpleNamespace

from yrobot.proprioception import AntennaPressDetector, FacePresenceTracker, ImuShockDetector


def test_antenna_press_detects_deflection_and_suppresses_gestures():
    det = AntennaPressDetector(threshold_rad=0.25, hold_s=0.10, cooldown_s=0.5, settle_s=0.3)
    # Active gesture suppresses deflection.
    assert det.process([0.8, 0.0], [0.17, 0.17], suppress=True, now=1.0) == []
    assert det.process([0.8, 0.0], [0.17, 0.17], suppress=False, now=1.2) == []

    # After settle, sustained deflection triggers left antenna event once.
    assert det.process([0.55, 0.17], [0.17, 0.17], suppress=False, now=2.0) == []
    events = det.process([0.55, 0.17], [0.17, 0.17], suppress=False, now=2.12)
    assert [e.kind for e in events] == ["antenna_left"]
    # Holding does not retrigger until release.
    assert det.process([0.55, 0.17], [0.17, 0.17], suppress=False, now=2.8) == []


def test_imu_shock_detects_pickup_and_ignores_none():
    det = ImuShockDetector(accel_dev_m_s2=4.0, gyro_rad_s=2.2, hold_s=0.08, cooldown_s=1.0)
    assert det.process(None, 1.0) is None
    calm = {"accelerometer": [0.1, 0.0, 9.81], "gyroscope": [0.1, 0.1, 0.0]}
    assert det.process(calm, 1.1) is None

    shake = {"accelerometer": [4.0, 2.0, 13.5], "gyroscope": [2.8, 0.5, 0.2]}
    assert det.process(shake, 2.0) is None
    ev = det.process(shake, 2.1)
    assert ev is not None and ev.kind == "imu_shock"


def test_face_presence_tracker_applies_enter_and_leave_hysteresis():
    tracker = FacePresenceTracker(enter_s=0.4, leave_s=2.0)
    seen = SimpleNamespace(detected=True, x=0.1, y=0.0)
    gone = SimpleNamespace(detected=False, x=None, y=None)

    assert tracker.process(seen, 1.0) is None
    ev_in = tracker.process(seen, 1.45)
    assert ev_in is not None and ev_in.kind == "face_enter"
    assert tracker.present is True

    # Brief dropout < leave_s does not drop presence.
    assert tracker.process(gone, 2.0) is None
    assert tracker.process(seen, 2.5) is None
    assert tracker.present is True

    assert tracker.process(gone, 3.0) is None
    ev_out = tracker.process(gone, 5.1)
    assert ev_out is not None and ev_out.kind == "face_leave"
    assert tracker.present is False
