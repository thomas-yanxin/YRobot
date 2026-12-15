"""Continuous, latest-only vision for the realtime duplex timeline.

Capture pauses or defers during active head motion so saccades never feed
blurred frames or trigger false scene changes. Baseline traffic stays at the
448 px single-slice model scale, while explicit visual detail cues or right
antenna inspection requests trigger a bounded one-shot HD burst (896 px,
up to 4 slices).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

try:  # optional: the Reachy media API can provide JPEG directly
    import cv2
except ImportError:  # pragma: no cover - exercised on the robot image
    cv2 = None

logger = logging.getLogger(__name__)

FRAME_MAX_DIM = 448
FRAME_JPEG_QUALITY = 80
HD_MAX_DIM = 896
HD_JPEG_QUALITY = 85
HD_MAX_SLICE_NUMS = 4
HD_COOLDOWN_S = 8.0
STILLNESS_MAX_WAIT_S = 0.35
STRONG_SCENE_DELTA = 0.12


def shrink_jpeg(
    bgr_frame: np.ndarray | None,
    *,
    max_dim: int = FRAME_MAX_DIM,
    quality: int = FRAME_JPEG_QUALITY,
) -> bytes | None:
    """Encode a frame at the target conversational vision scale."""
    if bgr_frame is None or cv2 is None:
        return None
    height, width = bgr_frame.shape[:2]
    scale = max_dim / max(height, width)
    if scale < 1.0:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        bgr_frame = cv2.resize(bgr_frame, size, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(
        ".jpg",
        bgr_frame,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    return encoded.tobytes() if ok else None


class SceneChangeDetector:
    """Compare tiny luminance signatures instead of full camera frames."""

    GRID = 16

    def __init__(self, threshold: float = 0.04) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("scene threshold must be between 0 and 1")
        self._threshold = threshold
        self._previous: np.ndarray | None = None

    def inspect_delta(self, bgr_frame: np.ndarray) -> tuple[float, np.ndarray]:
        """Compute normalized luminance delta against the committed baseline."""
        height, width = bgr_frame.shape[:2]
        ys = np.linspace(0, height - 1, self.GRID, dtype=np.intp)
        xs = np.linspace(0, width - 1, self.GRID, dtype=np.intp)
        sample = bgr_frame[np.ix_(ys, xs)].astype(np.float32)
        signature = 0.114 * sample[..., 0] + 0.587 * sample[..., 1] + 0.299 * sample[..., 2]
        if self._previous is None:
            return 1.0, signature
        delta = float(np.mean(np.abs(signature - self._previous))) / 255.0
        return delta, signature

    def inspect(self, bgr_frame: np.ndarray) -> tuple[bool, np.ndarray]:
        """Compute a 16x16 luminance signature and compare without committing."""
        delta, signature = self.inspect_delta(bgr_frame)
        return delta >= self._threshold, signature

    def commit_signature(self, signature: np.ndarray) -> None:
        """Record a previously inspected signature as the new baseline."""
        self._previous = signature


@dataclass(frozen=True)
class CapturedFrame:
    """One published JPEG frame paired with its requested slice budget."""

    jpeg: bytes
    max_slice_nums: int = 1
    hd: bool = False
    captured_at: float = 0.0


@dataclass(frozen=True)
class VisionStats:
    captured: int = 0
    changed: int = 0
    published: int = 0
    selected: int = 0
    sent: int = 0
    failures: int = 0
    hd_sent: int = 0


class LatestCamera(threading.Thread):
    """Capture continuously and publish only the newest crisp JPEG."""

    def __init__(
        self,
        media,
        active: Callable[[float], bool],
        *,
        capture_period_s: float = 1.0,
        idle_heartbeat_s: float = 3.0,
        scene_threshold: float = 0.04,
        is_still: Callable[[], bool] | None = None,
        hd_cooldown_s: float = HD_COOLDOWN_S,
    ) -> None:
        super().__init__(name="yrobot-camera", daemon=True)
        if capture_period_s <= 0 or idle_heartbeat_s <= 0:
            raise ValueError("camera periods must be positive")
        self._media = media
        self._active = active
        self._capture_period_s = capture_period_s
        self._idle_heartbeat_s = idle_heartbeat_s
        self._scene = SceneChangeDetector(scene_threshold)
        self._scene_threshold = scene_threshold
        self._is_still = is_still
        self._hd_cooldown_s = hd_cooldown_s
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._latest: tuple[int, CapturedFrame] | None = None
        self._sequence = 0
        self._taken_sequence = 0
        self._last_published_at = -1e9
        self._last_hd_at = -1e9
        self._pending_hd_slices: int = 0
        self._last_direct_jpeg: bytes | None = None
        self._stats = VisionStats()

    def close(self) -> None:
        self._halt.set()

    def request_hd(self, now: float | None = None, *, slices: int = HD_MAX_SLICE_NUMS) -> bool:
        """Schedule a one-shot HD frame on the next still capture if off cooldown."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if ts - self._last_hd_at < self._hd_cooldown_s:
                return False
            self._pending_hd_slices = max(2, int(slices))
            self._last_published_at = -1e9
            return True

    def request_immediate(self) -> None:
        """Force the next capture to publish immediately (for example on session rollover)."""
        with self._lock:
            self._last_published_at = -1e9

    def take_latest_frame(self) -> CapturedFrame | None:
        """Return each published frame + slice metadata at most once."""
        with self._lock:
            if self._latest is None or self._latest[0] == self._taken_sequence:
                return None
            self._taken_sequence, frame = self._latest
            self._stats = self._with_stat(selected=1)
            return frame

    def take_latest(self) -> bytes | None:
        """Return each published JPEG bytes at most once."""
        frame = self.take_latest_frame()
        return frame.jpeg if frame is not None else None

    def mark_sent(self, *, hd: bool = False) -> None:
        with self._lock:
            self._stats = self._with_stat(sent=1, hd_sent=int(hd))

    def stats(self) -> VisionStats:
        with self._lock:
            return self._stats

    def run(self) -> None:
        next_capture = 0.0
        while not self._halt.wait(0.02):
            now = time.monotonic()
            if now < next_capture:
                continue
            try:
                published_or_settled = self._capture(now)
            except Exception as exc:  # noqa: BLE001 - a camera miss must not kill audio
                logger.debug("camera capture skipped: %s", exc)
                with self._lock:
                    self._stats = self._with_stat(failures=1)
                published_or_settled = True
            next_capture = now + (self._capture_period_s if published_or_settled else 0.06)

    def _should_publish(self, changed: bool, now: float) -> bool:
        return (
            changed
            or self._active(now)
            or now - self._last_published_at >= self._idle_heartbeat_s
        )

    def _capture(self, now: float) -> bool:
        still = True if self._is_still is None else bool(self._is_still())
        with self._lock:
            pending_hd = self._pending_hd_slices
            last_pub = self._last_published_at
            last_hd = self._last_hd_at

        if not still:
            if self._active(now) and now - last_pub < self._capture_period_s + STILLNESS_MAX_WAIT_S:
                return False
            if not self._active(now) and now - last_pub < self._idle_heartbeat_s:
                return False

        max_slices = 1
        hd = False
        if cv2 is not None:
            frame = self._media.get_frame()
            if frame is None:
                return True
            delta, sig = self._scene.inspect_delta(frame)
            changed = still and (delta >= self._scene_threshold)
            publish = pending_hd > 0 or self._should_publish(changed, now)
            with self._lock:
                self._stats = self._with_stat(captured=1, changed=int(changed))
            if not publish:
                return True

            if pending_hd > 0 and still:
                jpeg = shrink_jpeg(frame, max_dim=HD_MAX_DIM, quality=HD_JPEG_QUALITY)
                max_slices = pending_hd
                hd = True
            elif (
                still
                and self._active(now)
                and delta >= STRONG_SCENE_DELTA
                and (now - last_hd) >= self._hd_cooldown_s
                and self._scene._previous is not None
            ):
                jpeg = shrink_jpeg(frame, max_dim=HD_MAX_DIM, quality=HD_JPEG_QUALITY)
                max_slices = 2
                hd = True
            else:
                jpeg = shrink_jpeg(frame)
            if not jpeg:
                return True
            if still:
                self._scene.commit_signature(sig)
        else:
            jpeg = self._media.get_frame_jpeg()
            changed = jpeg != self._last_direct_jpeg
            self._last_direct_jpeg = jpeg
            if not jpeg:
                return True
            publish = pending_hd > 0 or self._should_publish(changed, now)
            with self._lock:
                self._stats = self._with_stat(captured=1, changed=int(changed))
            if not publish:
                return True

        with self._lock:
            self._sequence += 1
            if hd:
                self._last_hd_at = now
                self._pending_hd_slices = 0
            self._latest = (
                self._sequence,
                CapturedFrame(jpeg=jpeg, max_slice_nums=max_slices, hd=hd, captured_at=now),
            )
            self._last_published_at = now
            self._stats = self._with_stat(published=1)
        return True

    def _with_stat(self, **increments: int) -> VisionStats:
        values = {
            name: getattr(self._stats, name) + increments.get(name, 0)
            for name in VisionStats.__dataclass_fields__
        }
        return VisionStats(**values)
