"""Application wiring: Reachy Mini app, session lifecycle and CLI.

Thread map (all communication is immutable data + atomic flags):

    main loop      microphone → VAD → turn controller → bounded audio queue
    yrobot-uplink  audio queue + latest JPEG → websocket (may block safely)
    yrobot-camera  camera → resize/JPEG → replaceable latest-frame slot
    yrobot-recv    gateway deltas → gate check → speaker queue / captions
    yrobot-speaker paced, interruptible playback (owns the audio pipeline)
    yrobot-motion  50 Hz choreographer (owns the robot pose)
    yrobot-doa     12 Hz sound compass → gaze targets
"""

from __future__ import annotations

import logging
import math
import os
import queue
import re
import threading
import time
from dataclasses import dataclass

import numpy as np
from dotenv import load_dotenv
from reachy_mini.apps.app import ReachyMiniApp
from reachy_mini.reachy_mini import ReachyMini

from yrobot.app_config import AppConfig, register_settings_routes
from yrobot.audio import Microphone, Speaker, UplinkGain, VoiceDetector, apply_audio_startup_config
from yrobot.barge import BargeConfig, BargeDecision, BargeDetector
from yrobot.config import Settings
from yrobot.gesture import GESTURE_CATALOG, GestureDirector, load_recorded_moves
from yrobot.motion import IDLE, LISTEN, MUTED, SPEAK, Choreographer, SoundCompass, head_yaw_of
from yrobot.proprioception import AntennaPressDetector, FacePresenceTracker, ImuShockDetector
from yrobot.realtime import Delta, RealtimeClient, ThinkFilter, prepare_voice_payload
from yrobot.session import ConversationMemory, RotationPolicy
from yrobot.turn import TurnGate
from yrobot.vision import CapturedFrame, LatestCamera, VisionStats

logger = logging.getLogger(__name__)

_VISUAL_DETAIL_CUE_RE = re.compile(
    r"看不太清|看清|凑近看|放大看|读一下|写的是什么|看不清|让我仔细看|"
    r"(?:look\s+closer|can['’]t\s+read|hard\s+to\s+see|zoom\s+in|read\s+the\s+text)",
    re.IGNORECASE,
)

FRAME_S = 0.02
AUDIO_PIPELINE_WARMUP_S = 1.0
ACTIVE_WINDOW_S = 10.0  # camera stays at 1 fps this long after the user spoke
# kv-cache burn rates measured on the live gateway (tokens/second, per frame).
# "Active chat ~85 tok/s" was measured WITH 1 fps vision; frames are counted
# separately here, so busy audio-only burn is ~28. Estimating 85 rotated
# sessions every ~85 s and wiped the model's memory mid-conversation
# (hardware log 2026-07-24).
KV_PER_S_IDLE, KV_PER_S_BUSY, KV_PER_FRAME = 13.0, 28.0, 64.0


@dataclass(frozen=True)
class UplinkPacket:
    """One captured audio unit waiting for the network sender."""

    audio: np.ndarray
    force_listen: bool
    captured_at: float
    input_id: str


class Conversation:
    """One full-duplex conversation across rotating gateway sessions."""

    def __init__(self, settings: Settings, mini: ReachyMini, stop: threading.Event) -> None:
        self._s = settings
        self._mini = mini
        self._stop = stop
        self._mic = Microphone(mini.media)
        self._detector = VoiceDetector(settings.vad_aggressiveness)
        self._speaker = Speaker(mini.media)
        self._gate = TurnGate()
        self._turn_lock = threading.Lock()
        self._agc = UplinkGain()
        self._barge = BargeDetector(
            BargeConfig(
                echo_similarity=settings.barge_echo_similarity,
                unexplained_db=settings.barge_unexplained_db,
                confirm_ms=settings.barge_confirm_ms,
                fast_confirm_ms=settings.barge_fast_confirm_ms,
                hard_confirm_ms=settings.barge_hard_confirm_ms,
                fast_echo_similarity=settings.barge_fast_echo_similarity,
                fast_unexplained_db=settings.barge_fast_unexplained_db,
            )
        )
        self._rotation = RotationPolicy(
            settings.session_budget_s,
            settings.kv_budget_tokens,
            grace_s=min(
                15.0,
                max(
                    5.0,
                    (295.0 if settings.realtime_mode == "video" else 590.0)
                    - settings.session_budget_s,
                ),
            ),
        )
        self._memory = ConversationMemory()
        self._voice_payload = prepare_voice_payload(settings)
        recorded_moves = (
            load_recorded_moves(settings.emotions_library) if settings.emotions_library else None
        )
        self._gesture_director = GestureDirector(recorded_moves=recorded_moves)
        self._antenna_press = AntennaPressDetector()
        self._imu_shock = ImuShockDetector()
        self._face_tracker = FacePresenceTracker()
        self._choreo = Choreographer(
            mini,
            speech_energy=self._speaker.speech_envelope,
            wobbling_active=self._has_local_wobbling(),
            tracked_face=self._latest_face,
            head_tracking_weight=settings.head_tracking_weight,
        )
        self._compass = SoundCompass(
            mini.media,
            current_head_yaw=self._current_head_yaw,
            user_active=self._confirmed_user_active,
            on_target=self._choreo.set_gaze_target,
            tracked_face=self._latest_face,
        )
        self._captions = ThinkFilter()
        self._session_dead = threading.Event()
        self._last_voice_at = -1e9
        self._last_user_onset_at = -1e9
        self._confirmed_voice_until = -1e9
        self._chunk_had_user_voice = False
        self._privacy_muted = False
        self._handling_until = -1e9
        self._slow_uplink_until = -1e9
        self._last_proprioception_poll = -1e9
        self._server_kv: float | None = None
        self._video_kv_est = 0.0
        self._last_logged_audio_onset_at = -1e9
        self._input_sequence = 0
        self._session_sequence = 0
        self._last_session_ended_at: float | None = None
        self._camera = (
            LatestCamera(
                mini.media,
                active=lambda now: (
                    not self._privacy_muted
                    and (now - self._last_voice_at < ACTIVE_WINDOW_S or self._speaker.audible(now))
                ),
                capture_period_s=settings.frame_period_active_s,
                idle_heartbeat_s=settings.frame_period_idle_s,
                scene_threshold=settings.scene_change_threshold,
                is_still=self._choreo.is_still,
            )
            if settings.send_video
            else None
        )

    def _has_local_wobbling(self) -> bool:
        audio = getattr(getattr(self._mini, "media", None), "audio", None)
        return callable(getattr(audio, "enable_wobbling", None))

    def _latest_face(self):
        return self._face_tracker.latest_face

    def run(self) -> None:
        started_recording = False
        started_playing = False
        started_wobbling = False
        started_tracking = False
        try:
            self._mini.media.start_recording()
            started_recording = True
            self._mini.media.start_playing()
            started_playing = True
            # Pollen's reference waits for the GStreamer pipelines to materialize
            # before writing/reading back XVF controls.
            if self._stop.wait(AUDIO_PIPELINE_WARMUP_S):
                return
            apply_audio_startup_config(self._mini.media)
            self._mini.enable_wobbling()
            started_wobbling = True
            if self._s.head_tracking_weight > 0:
                self._mini.start_head_tracking(weight=self._s.head_tracking_weight)
                started_tracking = True
            self._speaker.start()
            self._choreo.start()
            self._compass.start()
            if self._camera is not None:
                self._camera.start()
            while not self._stop.is_set():
                planned_rotation = self._one_session()
                if self._stop.is_set():
                    break
                if not planned_rotation:
                    self._stop.wait(self._s.reconnect_delay_s)
        finally:
            self._compass.close()
            self._choreo.close()
            self._speaker.close()
            if self._camera is not None:
                self._camera.close()
            for thread in (self._compass, self._choreo, self._speaker):
                if thread.is_alive():
                    thread.join(timeout=2)
            if self._camera is not None:
                if self._camera.is_alive():
                    self._camera.join(timeout=2)
                self._log_vision_stats("total", self._camera.stats())
            if started_wobbling:
                try:
                    self._mini.disable_wobbling()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("disable_wobbling failed: %s", exc)
            if started_tracking:
                try:
                    self._mini.stop_head_tracking()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("stop_head_tracking failed: %s", exc)
            try:
                self._mini.set_automatic_body_yaw(False)
            except Exception as exc:  # noqa: BLE001
                logger.debug("set_automatic_body_yaw(False) failed: %s", exc)
            if started_playing:
                try:
                    self._mini.media.stop_playing()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("stop_playing failed: %s", exc)
            if started_recording:
                try:
                    self._mini.media.stop_recording()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("stop_recording failed: %s", exc)

    # -- session ------------------------------------------------------------

    def _one_session(self) -> bool:
        self._session_dead.clear()
        self._captions = ThinkFilter()
        self._server_kv = None
        self._video_kv_est = 0.0
        self._last_logged_audio_onset_at = -1e9
        self._input_sequence = 0
        self._chunk_had_user_voice = False
        self._barge.reset()
        self._rotation.reset()
        self._session_sequence += 1
        session_sequence = self._session_sequence
        if session_sequence > 1:
            self._memory.update_context(
                face_present=self._face_tracker.present,
                gaze_deg=math.degrees(self._choreo.current_yaw()),
            )
        with self._turn_lock:
            self._gate = TurnGate()
            self._gesture_director.reset_turn()
        client = RealtimeClient(
            self._s,
            on_delta=lambda delta: self._on_delta(delta, session_sequence),
            on_closed=lambda reason: self._on_closed(reason, session_sequence),
            system_prompt=self._memory.prompt(self._s.effective_system_prompt),
            voice_payload=self._voice_payload,
        )
        try:
            client.open(stop_event=self._stop)
        except InterruptedError:
            client.close(reason="user_stop")
            return False
        except Exception as exc:  # noqa: BLE001 — queue/backend failures are routine
            logger.warning("session open failed: %s", exc)
            client.close()
            return False
        if self._camera is not None:
            self._camera.request_immediate()
        if self._last_session_ended_at is not None:
            logger.info(
                "session %d handoff gap %.0f ms",
                session_sequence,
                (time.monotonic() - self._last_session_ended_at) * 1000,
            )
        try:
            return self._uplink_loop(client)
        finally:
            self._last_session_ended_at = time.monotonic()
            # A transport/session boundary is also a playback boundary.
            # Never let buffered deltas from a dead session leak into the
            # reconnecting one.
            with self._turn_lock:
                final_epoch = self._speaker.interrupt()
                self._memory.mark_turn_end()
                self._gesture_director.reset_turn()
            self._choreo.cancel_gesture(self._last_session_ended_at)
            client.close(reason="rollover" if not self._stop.is_set() else "user_stop")
            self._speaker.wait_flushed(final_epoch, timeout=0.5)

    def _uplink_loop(self, client: RealtimeClient) -> bool:
        chunk_frames = self._s.chunk_ms // 20
        frames: list[np.ndarray] = []
        packets: queue.Queue[UplinkPacket] = queue.Queue(maxsize=4)
        sender_halt = threading.Event()
        camera = self._camera
        vision_start = camera.stats() if camera is not None else None
        sender = threading.Thread(
            target=self._send_loop,
            args=(client, packets, sender_halt, camera),
            name="yrobot-uplink",
            daemon=True,
        )
        sender.start()
        while self._mic.read_frames():  # drop audio captured during session setup
            pass
        t0 = time.monotonic()
        kv_est = 0.0
        last_poll = time.monotonic()
        last_gap_log = -1e9
        try:
            while not self._stop.is_set() and not self._session_dead.is_set():
                poll_at = time.monotonic()
                capture_gap = poll_at - last_poll
                last_poll = poll_at
                if capture_gap > 0.06 and poll_at - last_gap_log > 2.0:
                    logger.warning("microphone loop gap %.0f ms", capture_gap * 1000)
                    last_gap_log = poll_at
                frames.extend(self._process_mic())
                now = time.monotonic()
                with self._turn_lock:
                    timed_out = self._gate.timed_out(now)
                if timed_out:
                    logger.error("barge-in boundary timed out; reconnecting instead of replaying")
                    return False
                if self._privacy_muted:
                    frames.clear()
                    self._stop.wait(0.02)
                    continue
                # MiniCPM-o 4.5 only advances on complete one-second units.
                # A partial force packet can produce a synthetic listen while
                # never executing the force override, so never flush early.
                if len(frames) < chunk_frames:
                    continue
                raw_chunk = np.concatenate(frames[:chunk_frames])
                del frames[:chunk_frames]
                had_user_voice = self._chunk_had_user_voice
                self._chunk_had_user_voice = False
                chunk = self._agc.process(
                    raw_chunk,
                    playback_active=self._speaker.playing(now),
                    confirmed_user_voice=had_user_voice,
                )
                self._input_sequence += 1
                input_id = f"input_{self._input_sequence:08d}"
                with self._turn_lock:
                    force_listen = self._gate.chunk_force_listen()
                    flush_backlog = self._gate.consume_flush_backlog()
                self._enqueue_packet(
                    packets,
                    UplinkPacket(
                        chunk,
                        force_listen=force_listen,
                        captured_at=now,
                        input_id=input_id,
                    ),
                    # Flush stale silent/echo backlog once on the first forced unit.
                    flush_backlog=flush_backlog,
                )
                busy = self._speaker.audible(now) or self._confirmed_user_active(now)
                kv_est += (KV_PER_S_BUSY if busy else KV_PER_S_IDLE) * len(raw_chunk) / 16_000
                rotation_kv = self._server_kv
                if rotation_kv is None:
                    rotation_kv = kv_est + self._video_kv_est
                if self._should_rotate(now - t0, rotation_kv, now):
                    logger.info(
                        "rotating session (%.0f s, %.0f kv tokens%s)",
                        now - t0,
                        rotation_kv,
                        " server" if self._server_kv is not None else " estimated",
                    )
                    return True
            return False
        finally:
            sender_halt.set()
            sender.join(timeout=2)
            if camera is not None:
                assert vision_start is not None
                self._log_vision_stats("session", _stats_delta(camera.stats(), vision_start))

    def _send_loop(
        self,
        client: RealtimeClient,
        packets: queue.Queue[UplinkPacket],
        halt: threading.Event,
        camera: LatestCamera | None,
    ) -> None:
        """Serialize network writes without ever blocking mic capture."""
        while not halt.is_set() and not self._session_dead.is_set():
            try:
                packet = packets.get(timeout=0.05)
            except queue.Empty:
                continue
            captured: CapturedFrame | None = None
            if camera is not None and not self._privacy_muted:
                captured = camera.take_latest_frame()
            jpeg = captured.jpeg if captured is not None else None
            max_slices = captured.max_slice_nums if captured is not None else 1
            hd_frame = bool(captured is not None and captured.hd)
            started = time.monotonic()
            if hd_frame and started < getattr(self, "_slow_uplink_until", -1e9):
                max_slices = 1
                hd_frame = False
            queue_ms = (started - packet.captured_at) * 1000
            if packet.force_listen:
                with self._turn_lock:
                    self._gate.force_sent(
                        packet.input_id,
                        started,
                        captured_at=packet.captured_at,
                    )
            try:
                if max_slices > 1:
                    client.send_chunk(
                        packet.audio,
                        jpeg,
                        packet.force_listen,
                        packet.input_id,
                        max_slice_nums=max_slices,
                    )
                else:
                    client.send_chunk(
                        packet.audio,
                        jpeg,
                        packet.force_listen,
                        packet.input_id,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.info("uplink ended: %s", exc)
                self._session_dead.set()
                return
            sent_at = time.monotonic()
            send_ms = (sent_at - started) * 1000
            if packet.force_listen:
                logger.info(
                    "force_listen sent: %.0f ms from user onset, %.0f ms queue age, "
                    "%.0f ms websocket",
                    (sent_at - self._last_user_onset_at) * 1000,
                    queue_ms,
                    send_ms,
                )
            if jpeg is not None:
                slices_used = 1 if max_slices == 1 else 1 + max_slices
                self._video_kv_est += KV_PER_FRAME * slices_used
                if camera is not None:
                    camera.mark_sent(hd=hd_frame)
            if send_ms > 250:
                self._slow_uplink_until = sent_at + 15.0
            if send_ms > 300 or queue_ms > 150:
                logger.warning(
                    "slow uplink: websocket %.0f ms, queue age %.0f ms, depth %d, video=%s",
                    send_ms,
                    queue_ms,
                    packets.qsize(),
                    jpeg is not None,
                )

    @staticmethod
    def _enqueue_packet(
        packets: queue.Queue[UplinkPacket],
        packet: UplinkPacket,
        *,
        flush_backlog: bool = False,
    ) -> None:
        """Bound realtime backlog; retain the freshest audio under overload."""
        if flush_backlog:
            discarded = 0
            while True:
                try:
                    packets.get_nowait()
                    discarded += 1
                except queue.Empty:
                    break
            if discarded:
                logger.info("barge-in dropped %d stale queued uplink chunks", discarded)
        try:
            packets.put_nowait(packet)
            return
        except queue.Full:
            pass
        try:
            packets.get_nowait()
        except queue.Empty:
            pass
        packets.put_nowait(packet)
        logger.error("uplink backlog full: dropped oldest audio chunk")

    def _poll_proprioception(self, now: float) -> None:
        if now - self._last_proprioception_poll < 0.06:
            return
        self._last_proprioception_poll = now

        # 1. Face enter/leave (from already-running daemon YuNet tracker).
        try:
            face = self._mini.get_tracked_face(wait=False)
        except Exception:  # noqa: BLE001
            face = None
        face_ev = self._face_tracker.process(face, now)
        if face_ev is not None:
            logger.info("proprioception %s", face_ev.kind)
            self._memory.update_context(last_event=face_ev.kind)
            if face_ev.kind == "face_enter" and self._camera is not None:
                self._camera.request_immediate()

        # 2. IMU shock / pickup (Wireless hardware only; safe no-op on None).
        try:
            imu = getattr(self._mini, "imu", None)
        except Exception:  # noqa: BLE001
            imu = None
        shock_ev = self._imu_shock.process(imu, now)
        if shock_ev is not None:
            logger.info("IMU pickup/shake detected (%s); pausing motion briefly", shock_ev.detail)
            self._handling_until = now + 0.8
            self._choreo.pause_motion(0.8, now)
            self._memory.update_context(last_event="picked_up_or_shaken")

        # 3. Physical antenna button deflections.
        try:
            _, present_antennas = self._mini.get_current_joint_positions()
        except Exception:  # noqa: BLE001
            present_antennas = None
        suppress_antennas = self._choreo.has_active_gesture() or now < self._handling_until
        for ev in self._antenna_press.process(
            present_antennas,
            self._choreo.commanded_antennas(),
            suppress=suppress_antennas,
            now=now,
        ):
            if ev.kind == "antenna_left":
                self._privacy_muted = not self._privacy_muted
                logger.info("left antenna pressed: privacy mute=%s", self._privacy_muted)
                if self._privacy_muted:
                    with self._turn_lock:
                        self._speaker.interrupt()
                    self._barge.reset()
                    self._choreo.cancel_gesture(now)
                    self._choreo.set_mode(MUTED)
                    self._memory.update_context(last_event="privacy_muted")
                else:
                    self._choreo.set_mode(IDLE)
                    if self._camera is not None:
                        self._camera.request_immediate()
            elif ev.kind == "antenna_right":
                if self._speaker.audible(now) and not self._gate_latched():
                    logger.info("right antenna pressed while speaking: hard barge-in")
                    self._begin_barge(now)
                elif self._camera is not None:
                    logger.info("right antenna pressed: inspecting with HD frame")
                    self._camera.request_hd(now)
                    self._choreo.trigger_gesture(GESTURE_CATALOG["inspect"], now)

    def _process_mic(self) -> list[np.ndarray]:
        """Read mic frames; run VAD, tiered barge-in, proprioception and posture."""
        now_poll = time.monotonic()
        self._poll_proprioception(now_poll)
        out = self._mic.read_frames()
        if self._privacy_muted:
            self._barge.reset()
            self._choreo.set_mode(MUTED)
            return []
        # A device read may return several frames. Approximate their capture
        # times instead of assigning the oldest frame a timestamp in the
        # future after a delayed device read.
        now = time.monotonic() - FRAME_S * max(0, len(out) - 1)
        for frame in out:
            if now < self._handling_until:
                self._barge.reset()
                self._speaker.set_ducked(False)
                now += FRAME_S
                continue
            echo_active = self._speaker.echo_active(now)
            robot_turn_live = self._speaker.audible(now)
            voiced = self._detector.process(frame, now, floor_frozen=echo_active)
            if robot_turn_live and not self._gate_latched():
                if not echo_active:
                    self._barge.reset()
                    if voiced:
                        self._begin_barge(now)
                else:
                    decision = self._barge.process(
                        frame,
                        voiced=voiced,
                        raw_streak=self._detector.streak,
                        now=now,
                        echo_match=self._speaker.echo_match,
                    )
                    if decision is not None:
                        if decision.tier == "soft":
                            self._speaker.set_ducked(True)
                            logger.info(
                                "backchannel soft-duck started at %.0f ms (mic %.1f dB)",
                                decision.evidence_ms,
                                self._detector.last_db,
                            )
                        else:
                            self._begin_barge(now, decision=decision)
                self._speaker.set_ducked(self._barge.duck_active and not self._gate_latched())
            else:
                self._barge.reset()
                self._speaker.set_ducked(False)
            # Once a barge is latched, every voiced frame keeps force sticky.
            # While the robot is silent, ordinary user speech still drives
            # DoA/camera activity without creating an interruption.
            if voiced and (not echo_active or self._gate_latched()):
                self._mark_user_voice(now)
                self._chunk_had_user_voice = True
                with self._turn_lock:
                    self._gate.user_frame(True, False, now)
            now += FRAME_S
        now = time.monotonic()
        if self._speaker.playing(now):
            self._choreo.set_mode(SPEAK)
        elif self._confirmed_user_active(now) or self._gate_latched():
            self._choreo.set_mode(LISTEN)
        else:
            self._choreo.set_mode(IDLE)
        return out

    def _begin_barge(
        self,
        now: float,
        *,
        decision: BargeDecision | None = None,
    ) -> None:
        """Atomically suppress output and hard-stop the interrupted local turn."""
        with self._turn_lock:
            started = self._gate.user_frame(True, True, now)
            if started:
                self._captions = ThinkFilter()
                self._gesture_director.reset_turn()
                self._memory.mark_turn_end()
                epoch = self._speaker.interrupt()
        if started:
            self._choreo.cancel_gesture(now)
            onset_at = decision.onset_at if decision is not None else now
            self._mark_user_voice(onset_at)
            self._chunk_had_user_voice = True
            if decision is None:
                logger.info(
                    "barge-in: local playback discarded at epoch %d (mic %.1f dB); "
                    "force latched for next complete unit",
                    epoch,
                    self._detector.last_db,
                )
            else:
                match = decision.match
                logger.info(
                    "barge-in %s path: playback discarded at epoch %d after %.0f ms "
                    "(mic %.1f dB, similarity %.2f, unexplained %.1f dB, lag %.0f ms); "
                    "force latched for next complete unit",
                    decision.path,
                    epoch,
                    decision.evidence_ms,
                    self._detector.last_db,
                    match.similarity,
                    match.unexplained_db,
                    match.lag_ms,
                )

    def _mark_user_voice(self, now: float) -> None:
        if now - self._last_voice_at >= VoiceDetector.HANGOVER_S:
            self._last_user_onset_at = now
        self._last_voice_at = now
        self._confirmed_voice_until = max(
            self._confirmed_voice_until,
            now + VoiceDetector.HANGOVER_S,
        )

    def _confirmed_user_active(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return now < self._confirmed_voice_until

    def _gate_latched(self) -> bool:
        with self._turn_lock:
            return self._gate.latched

    def _current_head_yaw(self) -> float:
        """Read the daemon's cached physical pose; fall back during startup."""
        try:
            return head_yaw_of(np.asarray(self._mini.get_current_head_pose()))
        except Exception:  # noqa: BLE001
            return self._choreo.current_yaw()

    def _should_rotate(self, elapsed: float, kv_est: float, now: float) -> bool:
        quiet = (
            not self._gate_latched()
            and not self._speaker.audible(now)
            and not self._confirmed_user_active(now)
        )
        return self._rotation.should_rotate(elapsed_s=elapsed, kv_tokens=kv_est, quiet=quiet)

    # -- gateway callbacks (yrobot-recv thread) -------------------------------

    def _on_delta(self, delta: Delta, session_sequence: int | None = None) -> None:
        if session_sequence is not None and session_sequence != self._session_sequence:
            logger.debug("ignored delta from stale session %d", session_sequence)
            return
        now = delta.received_at
        kv = delta.metrics.get("kv_cache_length")
        if isinstance(kv, int | float):
            self._server_kv = float(kv)
        if delta.kind == "listen":
            with self._turn_lock:
                was_latched = self._gate.latched
                acknowledged = self._gate.model_listen(now, delta.input_id)
                if not self._gate.latched:
                    self._speaker.utterance_end(self._speaker.epoch)
                    self._memory.mark_turn_end()
                    self._gesture_director.reset_turn()
            if acknowledged:
                logger.info(
                    "force_listen acknowledged by %s: waiting for user turn end",
                    delta.input_id or "causal fallback",
                )
            elif was_latched:
                logger.info(
                    "ignored unmatched listen from %s; interrupted turn remains suppressed",
                    delta.input_id or "missing input_id",
                )
        elif delta.kind == "audio":
            with self._turn_lock:
                was_latched = self._gate.latched
                allowed = self._gate.model_audio(now, delta.response_id)
                if allowed:
                    epoch = self._speaker.epoch
                    self._speaker.play(epoch, delta.audio)
            if was_latched and allowed:
                logger.info("barge-in boundary complete: accepting new model response")
            if (
                allowed
                and self._last_user_onset_at > self._last_logged_audio_onset_at
                and now - self._last_user_onset_at < 30.0
            ):
                self._last_logged_audio_onset_at = self._last_user_onset_at
                logger.info(
                    "first accepted audio %.0f ms after confirmed voice onset (response %s)",
                    (now - self._last_user_onset_at) * 1000,
                    delta.response_id or "unknown",
                )
        elif delta.kind == "text":
            clip = None
            caption = ""
            with self._turn_lock:
                was_latched = self._gate.latched
                allowed = self._gate.model_text(now, delta.response_id)
                if allowed:
                    fragment = self._captions.feed(delta.text)
                    clean_fragment, clip = self._gesture_director.feed_text(fragment, now)
                    caption = clean_fragment.strip()
                    self._memory.append_assistant(clean_fragment)
            if was_latched and allowed:
                logger.info("barge-in boundary complete: accepting new model response")
            if caption and self._camera is not None and _VISUAL_DETAIL_CUE_RE.search(caption):
                if self._camera.request_hd(now):
                    logger.info("visual detail cue detected; scheduled one-shot HD frame")
            if clip is not None:
                self._choreo.trigger_gesture(clip, now)
                logger.info("gesture triggered by model: %s", clip.name)
            if caption:
                logger.info("robot: %s", caption)

    def _on_closed(self, reason: str, session_sequence: int | None = None) -> None:
        if session_sequence is not None and session_sequence != self._session_sequence:
            logger.debug("ignored close from stale session %d: %s", session_sequence, reason)
            return
        logger.info("session closed: %s", reason)
        self._session_dead.set()

    @staticmethod
    def _log_vision_stats(scope: str, stats: VisionStats) -> None:
        logger.info(
            "vision %s stats: captured=%d changed=%d published=%d selected=%d "
            "sent=%d hd=%d failures=%d",
            scope,
            stats.captured,
            stats.changed,
            stats.published,
            stats.selected,
            stats.sent,
            stats.hd_sent,
            stats.failures,
        )


def _stats_delta(after: VisionStats, before: VisionStats) -> VisionStats:
    """Return per-session counters from a camera shared across sessions."""
    return VisionStats(
        **{
            name: getattr(after, name) - getattr(before, name)
            for name in VisionStats.__dataclass_fields__
        }
    )


class Yrobot(ReachyMiniApp):
    """Reachy Mini app entry point (``reachy_mini_apps`` group)."""

    custom_app_url: str | None = "http://0.0.0.0:8042"

    def __init__(self, running_on_wireless: bool = False) -> None:
        load_dotenv()
        super().__init__(running_on_wireless=running_on_wireless)
        self._config = AppConfig()
        assert self.settings_app is not None
        register_settings_routes(self.settings_app, self._config)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        environment = self._config.effective_environment(os.environ)
        Conversation(Settings.from_env(environment), reachy_mini, stop_event).run()


def cli() -> None:
    """Run YRobot from a terminal (Ctrl-C to stop)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname).1s %(name)s: %(message)s"
    )
    app = Yrobot()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()


if __name__ == "__main__":
    cli()
