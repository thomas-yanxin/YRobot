"""Unit tests for the barge-in turn gate — the interruption reliability core."""

from yrobot.turn import LATCH_CAP_S, QUIET_S, TurnGate


def barge(gate: TurnGate, t: float) -> bool:
    return gate.user_frame(voiced=True, robot_audible=True, now=t)


def send_force(gate: TurnGate, input_id: str, t: float) -> None:
    assert gate.chunk_force_listen() is True
    gate.force_sent(input_id, t)


def test_barge_latches_and_requests_flush():
    gate = TurnGate()
    assert barge(gate, 1.0) is True
    assert gate.latched
    assert barge(gate, 1.02) is False  # already latched: no second flush


def test_no_barge_when_robot_silent():
    gate = TurnGate()
    assert gate.user_frame(voiced=True, robot_audible=False, now=1.0) is False
    assert not gate.latched


def test_stale_audio_discarded_while_latched():
    gate = TurnGate()
    barge(gate, 1.0)
    assert gate.model_audio(1.5) is False
    assert gate.model_audio(2.0) is False


def test_different_response_ids_do_not_release_stale_monologue():
    gate = TurnGate()
    assert barge(gate, 1.0) is True
    send_force(gate, "forced-1", 1.05)
    for i in range(20):
        assert gate.model_audio(1.10 + i * 0.02, f"branch-{i}") is False
    assert gate.latched


def test_text_branches_are_suppressed_until_safe_listen_boundary():
    gate = TurnGate()
    assert barge(gate, 1.0) is True
    send_force(gate, "forced-1", 1.05)
    assert gate.model_text(1.10, "branch-old-1") is False
    assert gate.model_text(1.12, "branch-old-2") is False
    assert gate.model_listen(1.20, "forced-1") is True
    assert gate.model_text(1.0 + QUIET_S + 0.01, "branch-new") is True
    assert not gate.latched


def test_force_listen_stays_sticky_until_matching_ack():
    gate = TurnGate()
    barge(gate, 1.0)
    assert gate.chunk_force_listen() is True
    assert gate.chunk_force_listen() is True
    gate.force_sent("forced-1", 1.2)
    assert gate.chunk_force_listen() is True
    assert gate.model_listen(1.4, "forced-1") is True
    assert gate.chunk_force_listen() is False


def test_new_user_speech_invalidates_an_earlier_unidentified_listen_ack():
    gate = TurnGate()
    barge(gate, 1.0)
    send_force(gate, "forced-1", 1.05)
    assert gate.model_listen(1.10, "") is True
    gate.user_frame(True, False, 1.20)
    assert gate.model_audio(1.20 + QUIET_S + 0.1, "different-branch") is False
    send_force(gate, "forced-2", 1.20 + QUIET_S + 0.11)
    assert gate.model_listen(1.20 + QUIET_S + 0.12, "forced-1") is False
    assert gate.model_listen(1.20 + QUIET_S + 0.13, "") is True


def test_matching_input_id_listen_immediately_opens_gate_for_fast_reply():
    gate = TurnGate()
    barge(gate, 1.0)
    send_force(gate, "forced-1", 1.05)
    assert gate.model_listen(1.10, "forced-1") is True
    assert not gate.latched
    assert not gate.chunk_force_listen()
    # Even a fast reply arriving < QUIET_S after voice is admitted cleanly.
    assert gate.model_audio(1.25, "new-answer") is True


def test_unidentified_listen_waits_for_quiet_before_releasing():
    gate = TurnGate()
    barge(gate, 1.0)
    send_force(gate, "forced-1", 1.05)
    assert gate.model_listen(1.10, "") is True
    assert gate.model_audio(1.0 + QUIET_S - 0.01, "too-early") is False
    send_force(gate, "forced-2", 1.0 + QUIET_S + 0.02)
    assert gate.model_listen(1.0 + QUIET_S + 0.05, "") is True
    assert gate.model_audio(1.0 + QUIET_S + 0.10, "new-answer") is True
    assert not gate.latched


def test_listen_before_first_force_is_not_a_boundary():
    gate = TurnGate()
    barge(gate, 1.0)
    assert gate.model_listen(1.01, "not-sent") is False
    assert gate.model_audio(1.0 + QUIET_S + 0.1) is False
    assert gate.latched


def test_reading_force_flag_does_not_fake_a_send():
    gate = TurnGate()
    barge(gate, 1.0)
    assert gate.chunk_force_listen() is True  # packet may still be dropped
    assert gate.model_listen(1.10, "dropped-packet") is False
    assert gate.chunk_force_listen() is True


def test_wrong_input_id_cannot_ack_latest_force():
    gate = TurnGate()
    barge(gate, 1.0)
    send_force(gate, "forced-latest", 1.05)
    assert gate.model_listen(1.10, "older-input") is False
    assert gate.latched


def test_missing_input_id_uses_causal_fallback_after_real_force():
    gate = TurnGate()
    barge(gate, 1.0)
    send_force(gate, "forced-latest", 1.05)
    assert gate.model_listen(1.10, "") is True
    assert gate.chunk_force_listen() is False


def test_latch_timeout_never_auto_releases_stale_output():
    gate = TurnGate()
    barge(gate, 1.0)
    assert gate.timed_out(1.0 + LATCH_CAP_S + 0.1)
    assert gate.model_audio(1.0 + LATCH_CAP_S + 0.2, "stale") is False
    assert gate.latched


def test_long_continuous_speech_does_not_timeout_when_acked():
    gate = TurnGate()
    assert barge(gate, 1.0) is True
    t = 1.0
    for sec in range(25):
        cap_t = t
        for _ in range(50):
            t += 0.02
            gate.user_frame(voiced=True, robot_audible=False, now=t)
            cap_t = t
            assert gate.timed_out(t) is False
        if gate.chunk_force_listen():
            input_id = f"forced-{sec}"
            gate.force_sent(input_id, t, captured_at=cap_t)
            assert gate.model_listen(t + 0.08, "") is True
        assert gate.timed_out(t + 0.08) is False
    assert gate.model_audio(t + QUIET_S + 0.1, "new-answer") is True
    assert not gate.latched


def test_timeout_triggers_after_unacked_cap_when_gateway_stops_acking():
    gate = TurnGate()
    barge(gate, 1.0)
    send_force(gate, "forced-1", 1.1)
    assert gate.model_listen(1.2, "") is True
    # Subsequent speech + forced send without ACK starts the unacked timer.
    gate.user_frame(True, False, 2.0)
    gate.force_sent("forced-2", 2.5, captured_at=2.0)
    assert not gate.timed_out(2.5 + LATCH_CAP_S - 0.05)
    assert gate.timed_out(2.5 + LATCH_CAP_S + 0.01)

    # Stale output arriving while unacked timer is None also arms the cap.
    gate2 = TurnGate()
    barge(gate2, 1.0)
    send_force(gate2, "f1", 1.1)
    assert gate2.model_listen(1.2, "") is True
    assert gate2.model_audio(1.3, "stale-early") is False  # before QUIET_S
    assert not gate2.timed_out(1.3 + LATCH_CAP_S - 0.05)
    assert gate2.timed_out(1.3 + LATCH_CAP_S + 0.01)


def test_capture_time_causality_rejects_unidentified_ack_if_voice_arrived_before_send():
    gate = TurnGate()
    barge(gate, 1.0)
    gate.user_frame(True, False, 1.52)  # voice frame after chunk capture (1.50)
    gate.force_sent("forced-1", 1.55, captured_at=1.50)
    # Without input_id, voice at 1.52 > captured_at 1.50 rejects unidentified listen.
    assert gate.model_listen(1.60, "") is False
    assert gate.chunk_force_listen() is True


def test_consume_flush_backlog_is_one_shot_on_latch_transition():
    gate = TurnGate()
    assert gate.consume_flush_backlog() is False
    assert barge(gate, 1.0) is True
    assert gate.consume_flush_backlog() is True
    assert gate.consume_flush_backlog() is False
    assert barge(gate, 1.02) is False
    assert gate.consume_flush_backlog() is False
