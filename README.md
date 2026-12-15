---
title: YRobot
emoji: 🤖
colorFrom: indigo
colorTo: pink
sdk: static
pinned: false
short_description: Full-duplex MiniCPM-o conversation for Reachy Mini
tags:
  - reachy_mini
  - reachy_mini_python_app
---

# YRobot

YRobot adds full-duplex audio, continuous vision, and expressive motion to Reachy Mini Wireless. It connects the robot to the [MiniCPM-o-4.5-Realtime API](https://platform.modelbest.cn/console/models/MiniCPM-o-4.5-Realtime) on ModelBest MAP.

You can interrupt the robot mid-sentence. YRobot clears local audio playback, turns toward the active speaker, and coordinates breathing, gaze, and gestures in one motion loop.

## Install and run

### Run as a Reachy Mini app

YRobot registers the `yrobot` entry point under `reachy_mini_apps` so the Reachy Mini dashboard manages its lifecycle.

Complete these steps to start YRobot from **Reachy Mini Control**:

1. Open **Applications** in **Reachy Mini Control**.
2. Install **YRobot**, then select **Start**.
3. Open the app settings icon on port `8042`.
4. Enter your `MAP_API_KEY`, then review the endpoint, TLS verification, video mode, proactive observation, and one-line persona settings.
5. Save the settings, then stop and start **YRobot** to apply the changes.

The dashboard writes saved settings to `~/.config/yrobot/settings.json` with `0600` file permissions. Process environment variables take precedence over saved dashboard values.

### Run from a terminal

You can also run YRobot from a terminal on Reachy Mini Wireless with Python 3.12 on the CM4, or on any host that reaches the Reachy Mini daemon.

Run these commands to install the package and start the CLI:

```bash
pip install -e .
export MAP_API_KEY="your-map-api-key"
yrobot
```

By default, YRobot connects to `wss://api.modelbest.cn/v1/realtime?mode=video&model=MiniCPM-o-4.5-Realtime`. For international deployments, set `YROBOT_REALTIME_URL` to `api.modelbest.ai`.

If you want voice-only mode without camera frames, set `YROBOT_REALTIME_MODE=audio` before you start YRobot. Audio mode disables camera transmission and proactive vision automatically.

See [`.env.example`](.env.example) for optional reference voices, `YROBOT_EMOTIONS_LIBRARY`, and acoustic tuning variables.

## Develop and test

### Set up a local environment

These steps configure a development environment on macOS or Linux with Python 3.11 or 3.12:

1. Create a virtual environment and install development dependencies:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

2. Run the unit tests and linter:

```bash
.venv/bin/pytest -v
.venv/bin/ruff check .
```

### Run with Reachy Mini Simulation

Use these steps to test YRobot without physical hardware:

1. Start **Simulation** in **Reachy Mini Control**, or run `reachy-mini-daemon --mockup-sim --headless`.
2. Export `MAP_API_KEY`, or point `YROBOT_REALTIME_URL` to a local compatible WebSocket server.
3. Run `.venv/bin/yrobot`.

### Check Reachy Mini app packaging

Run the official Reachy Mini packaging check before you publish:

```bash
.venv/bin/reachy-mini-app-assistant check .
```

## Runtime architecture

Each subsystem isolates real-time audio from slower camera encoding and network traffic.

| Concern | Mechanism | Module |
|---|---|---|
| Audio latency | Microphone capture and VAD run separately from camera encoding and WebSocket writes. Audio uses a bounded queue, and adaptive 0.25 to 0.8 s playback preroll absorbs server jitter. | `yrobot/main.py`, `yrobot/audio.py` |
| Barge-in | Clear near-end speech triggers a 140 ms fast path, and ambiguous double-talk takes a 500 ms safe path. A commit advances the playback epoch, calls `clear_player()`, and sends `force_listen` on one-second chunks until the model listens again. | `yrobot/barge.py`, `yrobot/turn.py`, `yrobot/main.py` |
| Echo and motor rejection | Each candidate compares against recent speaker PCM with a 4 kHz, 200 to 1000 Hz bandpass correlation check. Echo similarity, unexplained energy, speech shape, and a 40 ms gap tolerance filter out self-echo and chassis bumps. | `yrobot/barge.py`, `yrobot/audio.py` |
| Expressive motion | One 50 Hz `Choreographer` thread calls `set_automatic_body_yaw(False)` and owns robot pose. It blends breathing, prosody-driven antennas, DoA gaze, 12 procedural gestures, and optional `RecordedMoves` within joint limits. | `yrobot/motion.py`, `yrobot/gesture.py` |
| Sound localization | Direction-of-arrival samples require locally confirmed user voice. YRobot transforms angles with the daemon head pose, weights them by the XVF speech flag, and averages them on the circle. | `yrobot/motion.py`, `yrobot/main.py` |
| Continuous vision | A background camera thread captures frames while either side speaks and across session rotations. It publishes the latest frame at 1 fps during conversation, on scene changes, and on a 3 s idle heartbeat. | `yrobot/vision.py`, `yrobot/main.py` |
| Session rotation | Video sessions rotate after 280 s, before the 300 s server limit, and audio sessions rotate after 550 s, before the 600 s limit. Rotation waits for a quiet boundary with a 15 s grace period and carries a bounded assistant-side continuity note. | `yrobot/session.py`, `yrobot/main.py` |
| Voice and proactive prompts | Optional LLM and TTS reference WAV files use the `session.init` `voice` fields. Video mode appends a short proactive-observation rule to the system prompt unless you disable it. | `yrobot/config.py`, `yrobot/realtime.py` |

## Protocol

YRobot connects to `wss://api.modelbest.cn/v1/realtime` with `mode=video` or `mode=audio`, `model=MiniCPM-o-4.5-Realtime`, and the header `Authorization: Bearer <MAP_API_KEY>`.

The realtime session follows this sequence:

1. Wait for `session.queue_done`.
2. Send `session.init` with a system prompt that starts with `You are a helpful assistant.`.
3. Wait for `session.created`.
4. Send `input.append` units with `16,000` base64 float32 16 kHz mono samples and a unique `input_id`. Add `force_listen` during barge-in, and add base64 JPEG `video_frames` only when `mode=video`.
5. Receive `response.output.delta` events with `kind` set to `listen`, `text`, or `audio`. Audio deltas carry 24 kHz float32 PCM.

Only `listen` marks an utterance boundary, because text and audio arrive on independent streams. YRobot matches echoed `input_id` values for turn causality and falls back to guarded send and capture timestamps when `input_id` is absent.

## Privacy

YRobot sends microphone and camera data off the robot to the Gateway you configure.

- While YRobot runs, it streams 16 kHz microphone audio to the configured realtime Gateway.
- In video mode, it also transmits JPEG camera frames at about 1 fps during conversation, on scene changes, and on a 3 s idle heartbeat.
- Audio mode disables camera transmission.
- YRobot does not store microphone recordings or camera frames on local disk.
- The operator of your chosen Gateway controls remote processing, retention, and access.

Review this disclosure before you run YRobot around other people, and obtain any consent that local law requires.

## Repository layout

Regenerate the tracked file list with `git ls-files yrobot`.

| Path | Role |
|---|---|
| `yrobot/__init__.py` | Package version metadata. |
| `yrobot/config.py` | Frozen `Settings` dataclass, environment parsing, and URL normalization. |
| `yrobot/app_config.py` | Dashboard settings API and atomic `0600` persistence. |
| `yrobot/realtime.py` | MAP WebSocket client, WAV voice encoding, and `<think>` tag filter. |
| `yrobot/turn.py` | Barge-in turn gate state machine. |
| `yrobot/audio.py` | Microphone framing, VAD, echo matcher, 24 to 16 kHz resampler, and epoch speaker. |
| `yrobot/barge.py` | Two-path acoustic barge-in qualification. |
| `yrobot/vision.py` | Continuous scene-aware, latest-only camera worker. |
| `yrobot/session.py` | Quiet-boundary session rotation policy and bounded continuity memory. |
| `yrobot/motion.py` | Sound compass and 50 Hz pose choreographer. |
| `yrobot/gesture.py` | Procedural gesture catalog, `RecordedMoves` adapter, and streaming gesture director. |
| `yrobot/main.py` | Conversation wiring, session loop, `Yrobot` Reachy Mini app class, and `yrobot` CLI. |
| `yrobot/static/` | Reachy Mini dashboard settings UI. |

Every module docstring records the hardware, SDK, and Gateway constraints behind its constants. Read the docstring above a constant before you change its value.

## License

Apache-2.0
