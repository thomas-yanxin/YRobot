"""Unit tests for app-level helpers (no hardware, no network)."""

import queue
import threading
import time

import numpy as np

from yrobot.config import Settings
from yrobot.main import Conversation, UplinkPacket
from yrobot.realtime import Delta
from yrobot.turn import QUIET_S, TurnGate


def test_urgent_uplink_discards_stale_backlog():
    packets: queue.Queue[UplinkPacket] = queue.Queue(maxsize=4)
    old = np.zeros(16_000, np.float32)
    for captured_at in (1.0, 2.0, 3.0):
        packets.put(
            UplinkPacket(
                old,
                force_listen=False,
                captured_at=captured_at,
                input_id=f"old-{captured_at}",
            )
        )
    urgent = UplinkPacket(
        np.ones(16_000, np.float32),
        force_listen=True,
        captured_at=4.0,
        input_id="forced",
    )
    Conversation._enqueue_packet(packets, urgent, flush_backlog=True)
    assert packets.qsize() == 1
    assert packets.get_nowait() is urgent


def test_slow_websocket_sender_does_not_block_packet_producer():
    entered = threading.Event()
    release = threading.Event()

    class SlowClient:
        def send_chunk(self, audio, jpeg, force_listen, input_id):
            entered.set()
            release.wait(2.0)

    conversation = object.__new__(Conversation)
    conversation._session_dead = threading.Event()
    conversation._video_kv_est = 0.0
    conversation._turn_lock = threading.Lock()
    conversation._gate = TurnGate()
    packets: queue.Queue[UplinkPacket] = queue.Queue(maxsize=4)
    halt = threading.Event()
    packets.put(
        UplinkPacket(
            np.zeros(16_000, np.float32),
            False,
            time.monotonic(),
            "normal-1",
        )
    )
    sender = threading.Thread(
        target=conversation._send_loop,
        args=(SlowClient(), packets, halt, None),
    )
    sender.start()
    try:
        assert entered.wait(1.0)
        started = time.monotonic()
        Conversation._enqueue_packet(
            packets,
            UplinkPacket(
                np.ones(16_000, np.float32),
                False,
                time.monotonic(),
                "normal-2",
            ),
        )
        assert time.monotonic() - started < 0.05
    finally:
        halt.set()
        release.set()
        sender.join(timeout=2)


def _conversation_without_hardware() -> Conversation:
    class FakeMedia:
        pass

    class FakeMini:
        media = FakeMedia()

    return Conversation(
        Settings(head_tracking_weight=0.0),
        FakeMini(),
        threading.Event(),
    )


def test_barge_candidate_hard_stops_and_latches_force():
    conversation = _conversation_without_hardware()
    started = time.monotonic()
    old_epoch = conversation._speaker.epoch

    conversation._begin_barge(started)

    assert conversation._speaker.epoch == old_epoch + 1
    assert conversation._speaker._flush_event.is_set()
    assert conversation._gate.latched
    with conversation._turn_lock:
        assert conversation._gate.chunk_force_listen()


def test_interrupted_multi_branch_output_waits_for_force_listen_boundary():
    conversation = _conversation_without_hardware()
    pcm = np.ones(2400, np.float32)
    conversation._on_delta(Delta(kind="audio", audio=pcm, response_id="old"))
    conversation._speaker._q.get_nowait()

    started = time.monotonic()
    conversation._begin_barge(started)
    flush_event = conversation._speaker._q.get_nowait()
    assert flush_event[0] == "flush"
    conversation._on_delta(
        Delta(kind="audio", audio=pcm, response_id="old-branch-2", received_at=started + 0.04)
    )
    conversation._on_delta(
        Delta(kind="audio", audio=pcm, response_id="old-branch-3", received_at=started + 0.06)
    )
    assert conversation._speaker._q.empty()

    with conversation._turn_lock:
        assert conversation._gate.chunk_force_listen()
        conversation._gate.force_sent("forced-input", started + 0.08)
    conversation._on_delta(Delta(kind="listen", input_id="wrong-input", received_at=started + 0.09))
    assert conversation._gate.latched
    conversation._on_delta(
        Delta(kind="listen", input_id="forced-input", received_at=started + 0.10)
    )
    assert not conversation._gate.latched
    end_event = conversation._speaker._q.get_nowait()
    assert end_event[0] == "end"
    conversation._on_delta(
        Delta(
            kind="audio",
            audio=pcm,
            response_id="new-answer",
            received_at=started + QUIET_S + 0.10,
        )
    )
    event = conversation._speaker._q.get_nowait()
    assert event[0] == "audio"
    assert event[1] == conversation._speaker.epoch
    assert event[2] is pcm


def test_late_callbacks_from_rotated_session_cannot_poison_current_session():
    conversation = _conversation_without_hardware()
    conversation._session_sequence = 2
    pcm = np.ones(2400, np.float32)

    conversation._on_delta(Delta(kind="audio", audio=pcm), session_sequence=1)
    conversation._on_closed("late-close", session_sequence=1)

    assert conversation._speaker._q.empty()
    assert not conversation._session_dead.is_set()


def test_conversation_run_teardown_cleans_up_all_daemon_resources(monkeypatch):
    import yrobot.main as main_module

    class FakeMedia:
        def __init__(self):
            self.calls = []

        def start_recording(self):
            self.calls.append("start_recording")

        def stop_recording(self):
            self.calls.append("stop_recording")

        def start_playing(self):
            self.calls.append("start_playing")

        def stop_playing(self):
            self.calls.append("stop_playing")

        def get_audio_sample(self):
            return None

    class FakeMini:
        def __init__(self):
            self.media = FakeMedia()
            self.calls = []

        def enable_wobbling(self):
            self.calls.append("enable_wobbling")

        def disable_wobbling(self):
            self.calls.append("disable_wobbling")

        def start_head_tracking(self, weight=0.4):
            self.calls.append(("start_head_tracking", weight))

        def stop_head_tracking(self):
            self.calls.append("stop_head_tracking")

        def set_automatic_body_yaw(self, enabled):
            self.calls.append(("set_automatic_body_yaw", enabled))

    monkeypatch.setattr(main_module, "AUDIO_PIPELINE_WARMUP_S", 0.0)
    stop = threading.Event()
    mini = FakeMini()
    conversation = Conversation(
        Settings(url="wss://example.test/v1/realtime?mode=audio"),
        mini,
        stop,
    )
    monkeypatch.setattr(conversation, "_one_session", lambda: (stop.set(), False)[1])

    conversation.run()

    assert mini.media.calls == [
        "start_recording",
        "start_playing",
        "stop_playing",
        "stop_recording",
    ]
    assert "enable_wobbling" in mini.calls
    assert "disable_wobbling" in mini.calls
    assert ("start_head_tracking", 0.4) in mini.calls
    assert "stop_head_tracking" in mini.calls
    assert ("set_automatic_body_yaw", False) in mini.calls


def test_preroll_silent_fast_cancel_interrupts_without_echo_delay(monkeypatch):
    conversation = _conversation_without_hardware()
    conversation._speaker.play(conversation._speaker.epoch, np.ones(2400, np.float32))
    conversation._mic.read_frames = lambda: [np.full(320, 0.1, np.float32)]
    monkeypatch.setattr(conversation._detector, "process", lambda frame, now, floor_frozen: True)

    assert not conversation._speaker.echo_active(time.monotonic())
    conversation._process_mic()

    assert conversation._gate.latched is True
    assert conversation._speaker.epoch == 1


def test_model_text_triggers_gesture_and_strips_tags():
    conversation = _conversation_without_hardware()
    now = time.monotonic()

    conversation._on_delta(
        Delta(kind="text", text="好的！<act:nod/>", received_at=now),
    )

    assert conversation._choreo._active_gesture is not None
    assert conversation._choreo._active_gesture[0].name == "nod"
    prompt = conversation._memory.prompt("base")
    assert "好的！" in prompt
    assert "<act:nod/>" not in prompt


def test_barge_in_cancels_active_gesture_and_resets_director():
    conversation = _conversation_without_hardware()
    now = time.monotonic()
    conversation._on_delta(Delta(kind="text", text="你好呀<act:greet/>", received_at=now))
    assert conversation._choreo._active_gesture is not None

    conversation._begin_barge(now + 0.05)

    assert conversation._choreo._active_gesture is None
    assert conversation._choreo._fading_gesture is not None
    assert conversation._gesture_director._turn_text == ""


def test_force_sent_registered_before_send_chunk_handles_immediate_ack():
    conversation = _conversation_without_hardware()
    conversation._gate.user_frame(True, True, 1.0)
    packets: queue.Queue[UplinkPacket] = queue.Queue(maxsize=4)
    halt = threading.Event()
    done = threading.Event()

    class ImmediateAckClient:
        def send_chunk(self, audio, jpeg, force_listen, input_id):
            assert conversation._gate.model_listen(time.monotonic(), input_id) is True
            done.set()
            halt.set()

    packets.put(
        UplinkPacket(
            np.zeros(16_000, np.float32),
            force_listen=True,
            captured_at=1.0,
            input_id="forced-sync-ack",
        )
    )
    sender = threading.Thread(
        target=conversation._send_loop,
        args=(ImmediateAckClient(), packets, halt, None),
    )
    sender.start()
    try:
        assert done.wait(1.0)
        assert not conversation._gate.chunk_force_listen()
    finally:
        halt.set()
        sender.join(timeout=2)


def test_planned_rotation_skips_reconnect_delay(monkeypatch):
    import yrobot.main as main_module

    class FakeMedia:
        def start_recording(self):
            pass

        def stop_recording(self):
            pass

        def start_playing(self):
            pass

        def stop_playing(self):
            pass

    class FakeMini:
        media = FakeMedia()

        def enable_wobbling(self):
            pass

        def disable_wobbling(self):
            pass

        def set_automatic_body_yaw(self, enabled):
            pass

    monkeypatch.setattr(main_module, "AUDIO_PIPELINE_WARMUP_S", 0.0)
    stop = threading.Event()
    wait_calls: list[float] = []
    real_wait = stop.wait

    def tracked_wait(timeout=None):
        if timeout is not None and timeout > 0:
            wait_calls.append(timeout)
        return real_wait(0.0)

    monkeypatch.setattr(stop, "wait", tracked_wait)
    conversation = Conversation(
        Settings(
            url="wss://example.test/v1/realtime?mode=audio",
            head_tracking_weight=0.0,
            reconnect_delay_s=5.0,
        ),
        FakeMini(),
        stop,
    )
    sessions = [True, False]

    def fake_one_session():
        result = sessions.pop(0)
        if not sessions:
            stop.set()
        return result

    monkeypatch.setattr(conversation, "_one_session", fake_one_session)
    conversation.run()

    assert wait_calls == []


def test_backchannel_soft_ducks_without_barge_then_promotes_if_sustained(monkeypatch):
    conversation = _conversation_without_hardware()
    t_now = [time.monotonic()]
    conversation._speaker._pushed_until = t_now[0] + 5.0
    t_sig = np.arange(320, dtype=np.float32) / 16_000
    speech_frame = (0.08 * np.sin(2 * np.pi * 440 * t_sig)).astype(np.float32)
    conversation._mic.read_frames = lambda: [speech_frame]
    monkeypatch.setattr("yrobot.main.time.monotonic", lambda: t_now[0])
    monkeypatch.setattr(conversation._detector, "process", lambda f, t, floor_frozen: True)
    monkeypatch.setattr(
        conversation._speaker,
        "echo_match",
        lambda c, t: __import__("yrobot.audio", fromlist=["EchoMatch"]).EchoMatch(
            similarity=0.1, unexplained_db=-25.0
        ),
    )

    # Run 7 frames (140 ms): triggers soft duck without killing playback or latching TurnGate.
    for _ in range(7):
        t_now[0] += 0.02
        conversation._detector._streak += 1
        conversation._process_mic()
    assert conversation._speaker._duck_target < 0.5
    assert not conversation._gate.latched
    assert conversation._speaker.epoch == 0

    # Continue to 19 frames (380 ms): promotes to hard barge, clears speaker, latches TurnGate.
    for _ in range(12):
        t_now[0] += 0.02
        conversation._detector._streak += 1
        conversation._process_mic()
    assert conversation._gate.latched
    assert conversation._speaker.epoch == 1
    assert conversation._speaker._duck_target == 1.0


def test_visual_detail_cue_schedules_one_shot_hd_frame():
    conversation = _conversation_without_hardware()
    scheduled = []
    conversation._camera = type(
        "FakeCam",
        (),
        {"request_hd": staticmethod(lambda now, slices=4: scheduled.append(slices) or True)},
    )()
    conversation._on_delta(
        Delta(kind="text", text="我有点看不太清，让我仔细看看。", received_at=5.0)
    )
    assert scheduled == [4]


def test_left_and_right_antenna_press_actions():
    conversation = _conversation_without_hardware()
    conversation._mini.get_current_joint_positions = lambda: ([0.0] * 7, [0.45, 0.17])
    conversation._mini.get_tracked_face = lambda wait=False: None
    t0 = time.monotonic()
    for t in (t0, t0 + 0.12):
        conversation._last_proprioception_poll = -1e9
        conversation._poll_proprioception(t)
    assert conversation._privacy_muted is True
    assert conversation._choreo._mode == "muted"

    # Toggle mute off via second left press.
    conversation._last_proprioception_poll = -1e9
    conversation._mini.get_current_joint_positions = lambda: ([0.0] * 7, [0.17, 0.17])
    conversation._poll_proprioception(t0 + 0.20)
    conversation._mini.get_current_joint_positions = lambda: ([0.0] * 7, [0.45, 0.17])
    for t in (t0 + 1.0, t0 + 1.12):
        conversation._last_proprioception_poll = -1e9
        conversation._poll_proprioception(t)
    assert conversation._privacy_muted is False

    # Right antenna press while silent requests HD look and inspect gesture.
    hd_calls = []
    conversation._camera = type(
        "FakeCam",
        (),
        {"request_hd": staticmethod(lambda now, slices=4: hd_calls.append(now) or True)},
    )()
    conversation._mini.get_current_joint_positions = lambda: ([0.0] * 7, [0.17, 0.55])
    for t in (t0 + 2.0, t0 + 2.12):
        conversation._last_proprioception_poll = -1e9
        conversation._poll_proprioception(t)
    assert len(hd_calls) == 1
    assert conversation._choreo._active_gesture is not None
    assert conversation._choreo._active_gesture[0].name == "inspect"
