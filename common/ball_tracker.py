"""60 Hz OpenCV HSV ball tracker for the SO-101 Kendama benchmark.

Tracks a high-contrast ball (neon green, green, orange, red, blue, yellow, or white)
and estimates 2D image-plane / metric position and velocity: (x, y, vx, vy).

Key robustness features:
  - Background camera capture thread + MJPG fourcc so the 50 Hz RL loop never stalls
    on webcam exposure and never reads stale buffered frames.
  - Learned static + flickering background suppression (rejects dark-teal curtains,
    monitor bezels, status LEDs, and cycling RGB PC fans while preserving a moving ball).
  - Velocity-predicted kinematic gating + optional live cup tether constraint so the
    tracker cannot teleport to distant distractors during momentary motion blur.
  - Motion-blur fallback inside the local gate (catches fast green streaks whose
    apparent hue shifts toward yellow-olive over warm beige surfaces).
"""

from __future__ import annotations

import argparse
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

# Speeds up Windows Media Foundation (CAP_MSMF) camera open significantly.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


# Strict HSV bounds (OpenCV ranges: H in [0, 179], S in [0, 255], V in [0, 255]).
# Red wraps around H=0/179 so presets use a list of (lower, upper) pairs.
HSV_PRESETS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "orange": [((5, 130, 100), (22, 255, 255))],
    "neon_green": [((35, 100, 90), (85, 255, 255))],
    "green": [((48, 60, 28), (96, 255, 255))],
    "red": [((0, 130, 90), (10, 255, 255)), ((168, 130, 90), (179, 255, 255))],
    "blue": [((95, 110, 80), (135, 255, 255))],
    "yellow": [((20, 110, 100), (35, 255, 255))],
    "white": [((0, 0, 155), (179, 65, 255))],
}

# Wider HSV bounds used ONLY inside the tight velocity-predicted local gate to tolerate
# motion blur and marbled/specular highlights without admitting distant distractors.
RELAXED_HSV_PRESETS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "orange": [((3, 85, 70), (26, 255, 255))],
    "neon_green": [((32, 60, 55), (90, 255, 255))],
    "green": [((42, 32, 22), (100, 255, 255))],
    "red": [((0, 85, 65), (12, 255, 255)), ((165, 85, 65), (179, 255, 255))],
    "blue": [((92, 70, 55), (138, 255, 255))],
    "yellow": [((18, 70, 75), (38, 255, 255))],
    "white": [((0, 0, 135), (179, 80, 255))],
}

VALID_ROTATIONS = (0, 90, 180, 270)
VALID_BACKENDS = ("auto", "msmf", "dshow")


@dataclass
class BallState:
    detected: bool
    x_px: float
    y_px: float
    vx_px: float
    vy_px: float
    x_m: float
    y_m: float
    vx_m: float
    vy_m: float
    radius_px: float
    timestamp: float


class BallTracker:
    """Real-time OpenCV HSV + background-aware gated ball tracker."""

    def __init__(
        self,
        camera_index: int = 0,
        color: str = "orange",
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        meters_per_pixel: float = 0.001,
        min_radius_px: float = 5.0,
        max_radius_px: float | None = None,
        min_circularity: float | None = None,
        vel_alpha: float = 0.5,
        rotate: int = 0,
        flip_h: bool = False,
        flip_v: bool = False,
        threaded: bool = True,
        exposure: float | None = None,
        gain: float | None = None,
        digital_gain: float = 1.0,
        exclude_rects: list[tuple[int, int, int, int]] | None = None,
        backend: str = "auto",
    ) -> None:
        if cv2 is None:
            raise ImportError("opencv-python (cv2) is not installed.")
        if color not in HSV_PRESETS:
            raise ValueError(f"Unknown color '{color}'. Choose from {list(HSV_PRESETS)}.")
        if rotate not in VALID_ROTATIONS:
            raise ValueError(f"rotate must be one of {VALID_ROTATIONS}, got {rotate}.")
        if backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend}.")

        self.camera_index = camera_index
        self.color = color
        self.hsv_ranges = HSV_PRESETS[color]
        self.relaxed_hsv_ranges = RELAXED_HSV_PRESETS[color]
        self.width = width
        self.height = height
        self.fps = fps
        self.meters_per_pixel = meters_per_pixel
        self.min_radius_px = min_radius_px
        # Strict global re-acquisition shape gating (local gate uses relaxed bounds).
        default_max_r = 28.0 if color in ("white", "green") else 45.0
        default_min_circ = 0.55 if color == "white" else (0.42 if color == "green" else 0.25)
        self.max_radius_px = default_max_r if max_radius_px is None else max_radius_px
        self.min_circularity = default_min_circ if min_circularity is None else min_circularity
        self._min_fill_ratio = 0.45 if color == "white" else (0.38 if color == "green" else 0.0)
        self.vel_alpha = vel_alpha
        self.rotate = rotate
        self.flip_h = flip_h
        self.flip_v = flip_v
        self.threaded = threaded
        self.exposure = exposure
        self.gain = gain
        self.digital_gain = float(digital_gain)
        self.backend = backend
        self.backend_used: str = ""
        self.exclude_rects: list[tuple[int, int, int, int]] = list(exclude_rects or [])

        self._cap = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_raw: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0
        self._camera_fps: float = 0.0
        self._last_processed_seq: int = -1
        self._last_frame: np.ndarray | None = None
        self._last_state: BallState | None = None

        # White uses a larger open kernel to detach the white string; green uses a light
        # open + larger close kernel to bridge pale marbling / motion blur into one blob.
        open_k = 7 if color == "white" else (3 if color == "green" else 5)
        close_k = 9 if color == "green" else 5
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        self._close_kernel_relaxed = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (11 if color == "green" else 7, 11 if color == "green" else 7)
        )

        # Background model (populated by learn_background / capture_background)
        self._bg_bgr: np.ndarray | None = None
        self._bg_gr: np.ndarray | None = None
        self._bg_r: np.ndarray | None = None
        self._bg_static_color: np.ndarray | None = None
        self._bg_dynamic_color: np.ndarray | None = None

        # Kinematic tracking state
        self._prev_state: BallState | None = None
        self._track_pos: tuple[float, float] | None = None
        self._track_vel: tuple[float, float] = (0.0, 0.0)
        self._track_time: float | None = None
        self._track_radius: float = 11.0
        self._has_track: bool = False
        self._lost_since: float | None = None

        self.last_mask: np.ndarray | None = None

    @property
    def camera_fps(self) -> float:
        return self._camera_fps

    def set_exclude_rects(self, rects: list[tuple[int, int, int, int]]) -> None:
        self.exclude_rects = [
            (int(min(x1, x2)), int(min(y1, y2)), int(max(x1, x2)), int(max(y1, y2)))
            for x1, y1, x2, y2 in rects
        ]

    def reset_track(
        self,
        prior_px: tuple[float, float] | None = None,
        timestamp: float | None = None,
    ) -> None:
        """Reset temporal tracker state (optionally seeding a start-of-trial prior)."""
        now = time.perf_counter() if timestamp is None else timestamp
        self._prev_state = None
        self._last_state = None
        self._last_processed_seq = -1
        self._track_vel = (0.0, 0.0)
        self._lost_since = None
        if prior_px is not None:
            self._track_pos = (float(prior_px[0]), float(prior_px[1]))
            self._track_time = now
            self._has_track = True
        else:
            self._track_pos = None
            self._track_time = None
            self._has_track = False

    def clear_background(self) -> None:
        self._bg_bgr = None
        self._bg_gr = None
        self._bg_r = None
        self._bg_static_color = None
        self._bg_dynamic_color = None

    def learn_background(
        self,
        frames_bgr: list[np.ndarray],
        protect_circle: tuple[float, float, float] | None = None,
    ) -> None:
        """Learn static + flickering background distractors from already-oriented frames.

        Args:
            frames_bgr: Sequence of oriented BGR frames captured with stationary arm/camera.
            protect_circle: Optional `(cx, cy, radius_px)` region around the hanging ball
                that is never added to the background exclusion masks.
        """
        if not frames_bgr:
            return
        stack = np.stack(frames_bgr, axis=0)
        bg_bgr = np.median(stack, axis=0).astype(np.uint8)
        h, w = bg_bgr.shape[:2]

        color_hits = np.zeros((h, w), dtype=np.uint16)
        for frame in frames_bgr:
            blurred = cv2.GaussianBlur(frame, (3, 3), 0)
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
            m = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in self.relaxed_hsv_ranges:
                m |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            color_hits += (m > 0).astype(np.uint16)

        diffs = np.max(np.abs(stack.astype(np.int16) - bg_bgr[None].astype(np.int16)), axis=3)
        max_diff = np.max(diffs, axis=0)

        any_color = (color_hits >= 1).astype(np.uint8) * 255
        # Pixels that both match the ball color AND flicker over time (e.g. RGB PC fans)
        dyn_color = ((color_hits >= 1) & (max_diff > 22)).astype(np.uint8) * 255

        k_static = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_dyn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        bg_static = cv2.dilate(any_color, k_static)
        bg_dynamic = cv2.dilate(dyn_color, k_dyn)

        if protect_circle is not None:
            px, py, pr = protect_circle
            cv2.circle(bg_static, (int(round(px)), int(round(py))), int(round(pr)), 0, -1)
            cv2.circle(bg_dynamic, (int(round(px)), int(round(py))), int(round(pr)), 0, -1)

        self._bg_bgr = bg_bgr
        self._bg_gr = bg_bgr[:, :, 1].astype(np.int16) - bg_bgr[:, :, 2].astype(np.int16)
        self._bg_r = bg_bgr[:, :, 2].astype(np.int16)
        self._bg_static_color = bg_static
        self._bg_dynamic_color = bg_dynamic

    def capture_background(
        self,
        duration_s: float = 1.5,
        protect_circle: tuple[float, float, float] | None = None,
        max_frames: int = 45,
    ) -> int:
        """Sample oriented frames from the live camera and build the background model."""
        frames: list[np.ndarray] = []
        last_seq = -1
        t_end = time.perf_counter() + max(0.2, duration_s)
        while time.perf_counter() < t_end and len(frames) < max_frames:
            frame, _ts, seq = self.read_frame()
            if frame is not None and (not self.threaded or seq != last_seq):
                frames.append(frame.copy())
                last_seq = seq
            else:
                time.sleep(0.005)
        if frames:
            self.learn_background(frames, protect_circle=protect_circle)
        return len(frames)

    def orient_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Apply configured rotation and flips so the frame is upright before detection/display."""
        if self.rotate == 90:
            frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate == 180:
            frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_180)
        elif self.rotate == 270:
            frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

        if self.flip_h and self.flip_v:
            frame_bgr = cv2.flip(frame_bgr, -1)
        elif self.flip_h:
            frame_bgr = cv2.flip(frame_bgr, 1)
        elif self.flip_v:
            frame_bgr = cv2.flip(frame_bgr, 0)

        if self.digital_gain != 1.0:
            frame_bgr = cv2.convertScaleAbs(frame_bgr, alpha=self.digital_gain, beta=0)
        return frame_bgr

    def _capture_loop(self) -> None:
        ts_window: deque[float] = deque(maxlen=30)
        consec_fails = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                time.sleep(0.01)
                continue
            ok, raw = cap.read()
            now = time.perf_counter()
            if not ok or raw is None:
                consec_fails += 1
                if consec_fails == 25:
                    print(
                        f"[Camera] Stream dropped ({self.backend_used.upper()}); attempting reconnect...",
                        flush=True,
                    )
                    try:
                        cap.release()
                    except Exception:
                        pass
                    new_cap, first = self._try_open_backend(
                        self.backend_used or "dshow",
                        cv2.CAP_MSMF if self.backend_used == "msmf" else cv2.CAP_DSHOW,
                    )
                    if new_cap is not None:
                        self._cap = new_cap
                        consec_fails = 0
                        ts_window.clear()
                        if first is not None:
                            with self._lock:
                                self._latest_raw = first
                                self._latest_ts = time.perf_counter()
                                self._latest_seq += 1
                        print("[Camera] Reconnected.", flush=True)
                    else:
                        self._cap = None
                time.sleep(0.01)
                continue
            consec_fails = 0
            ts_window.append(now)
            if len(ts_window) >= 2:
                span = ts_window[-1] - ts_window[0]
                if span > 0.05:
                    self._camera_fps = (len(ts_window) - 1) / span
            with self._lock:
                self._latest_raw = raw
                self._latest_ts = now
                self._latest_seq += 1

    def _try_open_backend(self, backend_name: str, api_pref: int) -> tuple[object | None, np.ndarray | None]:
        cap = cv2.VideoCapture(self.camera_index, api_pref)
        if not cap.isOpened():
            cap.release()
            return None, None

        # On DSHOW, request MJPG only for HD (>640x480) streams; on 640x480 YUY2-only
        # cameras, forcing MJPG can produce corrupted frames on fast manual exposures.
        if backend_name == "dshow" and (self.width > 640 or self.height > 480):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.exposure is not None:
            ae_manual = 1.0 if backend_name == "msmf" else 0.25
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, ae_manual)
            cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
        if self.gain is not None:
            cap.set(cv2.CAP_PROP_GAIN, float(self.gain))

        ok, first = cap.read()
        if not ok or first is None:
            cap.release()
            return None, None
        # Re-apply manual exposure & gain AFTER stream start: some Windows DSHOW UVC drivers
        # reset hardware gain back to 0 when the filter graph starts on the first read().
        if self.exposure is not None or self.gain is not None:
            if self.exposure is not None:
                ae_manual = 1.0 if backend_name == "msmf" else 0.25
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, ae_manual)
                cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
            if self.gain is not None:
                cap.set(cv2.CAP_PROP_GAIN, float(self.gain))
            for _ in range(3):
                ok2, f2 = cap.read()
                if ok2 and f2 is not None:
                    first = f2
        return cap, first

    def open(self) -> None:
        if self.backend == "msmf":
            candidates = [("msmf", cv2.CAP_MSMF)]
        elif self.backend == "dshow":
            candidates = [("dshow", cv2.CAP_DSHOW)]
        else:
            # Prefer MSMF on Windows (often 2-3x faster FPS than DSHOW on USB UVC cameras),
            # falling back seamlessly to DSHOW / default if MSMF is unavailable.
            candidates = [
                ("msmf", cv2.CAP_MSMF),
                ("dshow", cv2.CAP_DSHOW),
                ("any", cv2.CAP_ANY),
            ]

        cap = None
        first_frame = None
        used = ""
        for name, api in candidates:
            cap, first_frame = self._try_open_backend(name, api)
            if cap is not None:
                used = name
                break
        if cap is None:
            raise RuntimeError(f"Could not open camera index {self.camera_index} (backend={self.backend})")

        self._cap = cap
        self.backend_used = used
        self._latest_raw = first_frame
        self._latest_ts = time.perf_counter()
        self._latest_seq = 1 if first_frame is not None else 0
        self._camera_fps = 0.0
        self.reset_track()

        if self.threaded:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._capture_loop, name="BallTrackerCapture", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "BallTracker":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _apply_exclusions(self, mask: np.ndarray, fg_diff: np.ndarray | None) -> None:
        for x1, y1, x2, y2 in self.exclude_rects:
            mask[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)] = 0
        if self._bg_bgr is not None and fg_diff is not None:
            if self._bg_dynamic_color is not None:
                mask[self._bg_dynamic_color > 0] = 0
            if self._bg_static_color is not None:
                mask[(self._bg_static_color > 0) & (fg_diff < 32)] = 0

    def _build_mask(
        self,
        frame_bgr: np.ndarray,
        blurred: np.ndarray,
        hsv: np.ndarray,
        fg_diff: np.ndarray | None,
        mode: str,
    ) -> np.ndarray:
        """Build binary candidate mask for mode in {'strict', 'relaxed', 'motion_blur'}."""
        if (
            mode == "motion_blur"
            and self.color in ("green", "neon_green")
            and self._bg_bgr is not None
            and self._bg_gr is not None
            and self._bg_r is not None
            and fg_diff is not None
        ):
            # When a green/teal ball motion-blurs across a warm beige surface, its blended
            # hue shifts toward yellow-olive (H ~ 20-40) and S drops, but (G - R) shifts
            # sharply upward while R drops relative to the static background.
            g = blurred[:, :, 1].astype(np.int16)
            r = blurred[:, :, 2].astype(np.int16)
            d_gr = (g - r) - self._bg_gr
            d_r = r - self._bg_r
            h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            mask = (
                (fg_diff >= 18)
                & (d_gr >= 10)
                & (d_r <= -10)
                & (h_ch >= 18)
                & (h_ch <= 102)
                & (s_ch >= 18)
                & (v_ch >= 22)
                & (v_ch <= 170)
            ).astype(np.uint8) * 255
        else:
            ranges = self.relaxed_hsv_ranges if mode == "relaxed" else self.hsv_ranges
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))

        self._apply_exclusions(mask, fg_diff)
        # Keep relaxed local-gate masks un-eroded so thin motion-blurred streaks survive;
        # strict global masks still apply MORPH_OPEN to reject isolated background speckles.
        if mode == "strict":
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel)
        close_k = self._close_kernel if mode == "strict" else self._close_kernel_relaxed
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
        return mask

    def _pick_in_gate(
        self,
        mask: np.ndarray,
        pred_x: float,
        pred_y: float,
        gate_r: float,
        cup_px: tuple[float, float] | None,
        max_tether_px: float | None,
        min_area: float = 16.0,
        max_area: float = 1600.0,
    ) -> tuple[float, float, float] | None:
        h, w = mask.shape[:2]
        gate_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(gate_mask, (int(round(pred_x)), int(round(pred_y))), int(round(gate_r)), 255, -1)
        local_mask = mask & gate_mask
        contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cands: list[tuple[float, float, float, float]] = []
        max_r = max(42.0, self.max_radius_px or 42.0)
        min_r = max(3.5, self.min_radius_px - 1.0)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if radius < min_r or radius > max_r:
                continue
            perimeter = cv2.arcLength(cnt, True)
            if perimeter <= 1e-6:
                continue
            circularity = float(4.0 * math.pi * area / (perimeter * perimeter))
            fill_ratio = float(area / max(1e-6, math.pi * radius * radius))
            if circularity < 0.16 or fill_ratio < 0.16:
                continue
            moments = cv2.moments(cnt)
            if moments["m00"] > 1e-6:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            if cup_px is not None and max_tether_px is not None:
                if math.hypot(cx - cup_px[0], cy - cup_px[1]) > max_tether_px:
                    continue
            dist = math.hypot(cx - pred_x, cy - pred_y)
            if dist > gate_r:
                continue
            prox = 1.0 / (1.0 + dist / 45.0)
            size_score = math.exp(-0.5 * ((min(radius, 24.0) - self._track_radius) / 10.0) ** 2)
            shape_bonus = 0.5 + 0.5 * min(1.0, circularity + fill_ratio)
            score = prox * (0.4 + 0.6 * size_score) * shape_bonus * math.sqrt(min(area, 400.0))
            cands.append((score, float(cx), float(cy), float(radius)))

        if not cands:
            return None
        _, cx, cy, r = max(cands, key=lambda item: item[0])
        return (cx, cy, r)

    def detect_in_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float | None = None,
        cup_px: tuple[float, float] | None = None,
        max_tether_px: float | None = None,
    ) -> BallState:
        """Detect ball in an already-oriented BGR image and update velocity estimate."""
        now = time.perf_counter() if timestamp is None else timestamp
        frame_h, frame_w = frame_bgr.shape[:2]
        blurred = cv2.GaussianBlur(frame_bgr, (3, 3), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        fg_diff: np.ndarray | None = None
        if self._bg_bgr is not None and self._bg_bgr.shape[:2] == (frame_h, frame_w):
            fg_diff = cv2.absdiff(frame_bgr, self._bg_bgr).max(axis=2)

        dt_track = (
            max(1e-3, now - self._track_time) if self._track_time is not None else 0.02
        )
        use_gate = self._has_track and self._track_pos is not None and dt_track < 0.8
        pred_x, pred_y = self._track_pos if self._track_pos is not None else (frame_w * 0.5, frame_h * 0.5)

        if use_gate:
            dt_pred = min(dt_track, 0.12)
            g_px = min(15000.0, 9.81 / max(1e-4, self.meters_per_pixel)) if self.meters_per_pixel > 0 else 0.0
            pred_x = float(np.clip(pred_x + self._track_vel[0] * dt_pred * 0.7, 0.0, frame_w - 1.0))
            pred_y = float(
                np.clip(
                    pred_y + self._track_vel[1] * dt_pred * 0.7 + 0.5 * g_px * (dt_pred ** 2) * 0.5,
                    0.0,
                    frame_h - 1.0,
                )
            )
            gate_r = min(280.0, 65.0 + 2200.0 * dt_track)
        else:
            gate_r = float("inf")

        best_circle: tuple[float, float, float] | None = None

        # PASS 1: Local velocity-predicted gate (motion-blur & marbling tolerant)
        if use_gate:
            mask_rel = self._build_mask(frame_bgr, blurred, hsv, fg_diff, mode="relaxed")
            self.last_mask = mask_rel
            best_circle = self._pick_in_gate(
                mask_rel, pred_x, pred_y, gate_r, cup_px=cup_px, max_tether_px=max_tether_px
            )
            # PASS 1B: Motion-blur foreground green-shift fallback inside local gate
            if best_circle is None and self.color in ("green", "neon_green") and fg_diff is not None:
                mask_mb = self._build_mask(frame_bgr, blurred, hsv, fg_diff, mode="motion_blur")
                best_circle = self._pick_in_gate(
                    mask_mb,
                    pred_x,
                    pred_y,
                    gate_r,
                    cup_px=cup_px,
                    max_tether_px=max_tether_px,
                    min_area=45.0,
                    max_area=1200.0,
                )
                if best_circle is not None:
                    self.last_mask = mask_rel | mask_mb

        # PASS 2: Global strict re-acquisition (if unseeded or lost >= 0.12s)
        allow_global = (not use_gate) or (
            self._lost_since is not None and (now - self._lost_since) >= 0.12
        )
        if best_circle is None and allow_global:
            mask_strict = self._build_mask(frame_bgr, blurred, hsv, fg_diff, mode="strict")
            self.last_mask = mask_strict
            contours, _ = cv2.findContours(mask_strict, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            candidates: list[tuple[float, float, float, float, float]] = []
            min_area = max(35.0, math.pi * (self.min_radius_px ** 2) * 0.45)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area:
                    continue
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)
                if radius < self.min_radius_px:
                    continue
                if self.max_radius_px is not None and radius > self.max_radius_px:
                    continue
                perimeter = cv2.arcLength(cnt, True)
                if perimeter <= 1e-6:
                    continue
                circularity = float(4.0 * math.pi * area / (perimeter * perimeter))
                fill_ratio = float(area / max(1e-6, math.pi * radius * radius))
                if circularity < self.min_circularity:
                    continue
                if fill_ratio < self._min_fill_ratio:
                    continue
                moments = cv2.moments(cnt)
                if moments["m00"] > 1e-6:
                    cx = float(moments["m10"] / moments["m00"])
                    cy = float(moments["m01"] / moments["m00"])
                if cup_px is not None and max_tether_px is not None:
                    if math.hypot(cx - cup_px[0], cy - cup_px[1]) > max_tether_px:
                        continue

                fg_boost = 1.0
                if fg_diff is not None and self._has_track:
                    cm = np.zeros((frame_h, frame_w), dtype=np.uint8)
                    cv2.drawContours(cm, [cnt], -1, 255, -1)
                    med_fg = float(np.median(fg_diff[cm > 0]))
                    if med_fg < 16.0:
                        continue
                    fg_boost = min(2.0, med_fg / 25.0)

                candidates.append(
                    (float(cx), float(cy), float(radius), float(area), circularity * fill_ratio * fg_boost)
                )

            if candidates:
                if self.color in ("white", "green"):
                    chosen = max(
                        candidates,
                        key=lambda c: c[4] * (math.sqrt(min(c[3], 350.0)) if self.color == "green" else 1.0),
                    )
                else:
                    chosen = max(candidates, key=lambda c: c[3] * max(0.2, c[4]))
                best_circle = (chosen[0], chosen[1], chosen[2])

        if best_circle is None:
            if self._lost_since is None:
                self._lost_since = now
            if self._prev_state is not None:
                return BallState(
                    detected=False,
                    x_px=self._prev_state.x_px,
                    y_px=self._prev_state.y_px,
                    vx_px=self._prev_state.vx_px * 0.8,
                    vy_px=self._prev_state.vy_px * 0.8,
                    x_m=self._prev_state.x_m,
                    y_m=self._prev_state.y_m,
                    vx_m=self._prev_state.vx_m * 0.8,
                    vy_m=self._prev_state.vy_m * 0.8,
                    radius_px=0.0,
                    timestamp=now,
                )
            return BallState(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, now)

        cx, cy, radius = best_circle
        vx_px, vy_px = 0.0, 0.0
        if (
            self._prev_state is not None
            and self._prev_state.detected
            and (now - self._prev_state.timestamp) < 0.4
        ):
            dt = max(1e-4, now - self._prev_state.timestamp)
            max_v_px = 4.0 / max(1e-4, self.meters_per_pixel) if self.meters_per_pixel > 0 else 4000.0
            raw_vx = float(np.clip((cx - self._prev_state.x_px) / dt, -max_v_px, max_v_px))
            raw_vy = float(np.clip((cy - self._prev_state.y_px) / dt, -max_v_px, max_v_px))
            a = self.vel_alpha
            vx_px = a * raw_vx + (1.0 - a) * self._prev_state.vx_px
            vy_px = a * raw_vy + (1.0 - a) * self._prev_state.vy_px

        # Update kinematic track state
        self._track_pos = (cx, cy)
        self._track_vel = (vx_px, vy_px)
        self._track_time = now
        self._track_radius = 0.8 * self._track_radius + 0.2 * min(radius, 18.0)
        self._has_track = True
        self._lost_since = None

        # Convert image coordinates to right-handed metric frame (+x right, +y up).
        s = self.meters_per_pixel
        x_m = (cx - frame_w * 0.5) * s
        y_m = (frame_h * 0.5 - cy) * s
        vx_m = vx_px * s
        vy_m = -vy_px * s

        state = BallState(
            detected=True,
            x_px=cx,
            y_px=cy,
            vx_px=vx_px,
            vy_px=vy_px,
            x_m=x_m,
            y_m=y_m,
            vx_m=vx_m,
            vy_m=vy_m,
            radius_px=radius,
            timestamp=now,
        )
        self._prev_state = state
        return state

    def read_frame(self) -> tuple[np.ndarray | None, float, int]:
        """Thread-safe grab of the latest oriented BGR frame, timestamp, and sequence id."""
        if self._cap is None:
            raise RuntimeError("BallTracker camera is not open. Call open() first.")
        if self.threaded:
            with self._lock:
                raw = self._latest_raw
                ts = self._latest_ts
                seq = self._latest_seq
            if raw is None:
                return None, time.perf_counter(), seq
            return self.orient_frame(raw.copy()), ts, seq

        ok, raw = self._cap.read()
        now = time.perf_counter()
        if not ok or raw is None:
            return None, now, self._latest_seq
        self._latest_seq += 1
        return self.orient_frame(raw), now, self._latest_seq

    def read(
        self,
        cup_px: tuple[float, float] | None = None,
        max_tether_px: float | None = None,
    ) -> tuple[np.ndarray | None, BallState]:
        """Return latest oriented frame and ball state (non-blocking when threaded)."""
        frame, ts, seq = self.read_frame()
        if frame is None:
            return None, BallState(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ts)

        # If no new camera frame arrived since last poll (e.g. 50 Hz RL on 30 Hz webcam),
        # return the cached state rather than dividing by dt=0.
        if self.threaded and seq == self._last_processed_seq and self._last_state is not None:
            return self._last_frame, self._last_state

        state = self.detect_in_frame(frame, timestamp=ts, cup_px=cup_px, max_tether_px=max_tether_px)
        self._last_processed_seq = seq
        self._last_frame = frame
        self._last_state = state
        return frame, state


def main() -> None:
    parser = argparse.ArgumentParser(description="Live preview (or single-image test) for HSV ball tracker")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=list(VALID_BACKENDS), default="auto")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--color", choices=list(HSV_PRESETS), default="orange")
    parser.add_argument("--mpp", type=float, default=0.001, help="Meters per pixel at cup plane")
    parser.add_argument("--rotate", type=int, choices=list(VALID_ROTATIONS), default=0, help="Rotate image clockwise (deg)")
    parser.add_argument("--flip-h", action="store_true", help="Mirror image horizontally")
    parser.add_argument("--flip-v", action="store_true", help="Flip image vertically")
    parser.add_argument("--exposure", type=float, default=None, help="Manual camera exposure (try -5 or -4 for crisp 30 FPS on this webcam)")
    parser.add_argument("--gain", type=float, default=None, help="Optional manual camera gain (e.g. 255 with short --exposure)")
    parser.add_argument("--digital-gain", type=float, default=1.0, help="Fast software brightness multiplier (e.g. 2.0-2.5) that preserves hue/saturation at 30 FPS")
    parser.add_argument("--min-radius", type=float, default=5.0)
    parser.add_argument("--max-radius", type=float, default=None)
    parser.add_argument("--bg-sub", action="store_true", help="Capture 1.5s background on startup (hold ball out of view or still)")
    parser.add_argument("--show-mask", action="store_true", help="Also display binary HSV threshold mask")
    parser.add_argument("--image", type=str, default=None, help="Test detection on a static image path instead of webcam")
    args = parser.parse_args()

    tracker = BallTracker(
        camera_index=args.camera,
        color=args.color,
        width=args.width,
        height=args.height,
        meters_per_pixel=args.mpp,
        min_radius_px=args.min_radius,
        max_radius_px=args.max_radius,
        rotate=args.rotate,
        flip_h=args.flip_h,
        flip_v=args.flip_v,
        exposure=args.exposure,
        gain=args.gain,
        digital_gain=args.digital_gain,
        backend=args.backend,
    )

    if args.image is not None:
        raw = cv2.imread(args.image)
        if raw is None:
            raise FileNotFoundError(f"Could not load image: {args.image}")
        frame = tracker.orient_frame(raw)
        state = tracker.detect_in_frame(frame)
        print(
            f"detected={state.detected} px=({state.x_px:.1f}, {state.y_px:.1f}) "
            f"r={state.radius_px:.1f}px"
        )
        if state.detected:
            center = (int(state.x_px), int(state.y_px))
            cv2.circle(frame, center, int(state.radius_px), (0, 255, 0), 2)
            cv2.circle(frame, center, 3, (0, 0, 255), -1)
        cv2.imshow("SO-101 Ball Tracker", frame)
        if args.show_mask and tracker.last_mask is not None:
            cv2.imshow("SO-101 Ball Mask", tracker.last_mask)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    with tracker:
        if args.bg_sub:
            print("Learning background for 1.5s...")
            n = tracker.capture_background(duration_s=1.5)
            print(f"Learned background from {n} frames (camera ~{tracker.camera_fps:.1f} FPS).")
        print("Press 'b' to re-learn background, 'r' to reset track, 'q' to quit.")
        while True:
            frame, state = tracker.read()
            if frame is None:
                continue
            vis = frame.copy()
            if state.detected:
                center = (int(state.x_px), int(state.y_px))
                cv2.circle(vis, center, int(state.radius_px), (0, 255, 0), 2)
                cv2.circle(vis, center, 3, (0, 0, 255), -1)
                label = (
                    f"x={state.x_m:+.3f}m y={state.y_m:+.3f}m vy={state.vy_m:+.2f}m/s "
                    f"r={state.radius_px:.0f}px cam={tracker.camera_fps:.0f}fps"
                )
                cv2.putText(vis, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            else:
                cv2.putText(
                    vis,
                    f"NO BALL DETECTED (cam={tracker.camera_fps:.0f}fps)",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )
            cv2.imshow("SO-101 Ball Tracker", vis)
            if args.show_mask and tracker.last_mask is not None:
                cv2.imshow("SO-101 Ball Mask", tracker.last_mask)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                n = tracker.capture_background(duration_s=1.5)
                print(f"Re-learned background from {n} frames.")
            if key == ord("r"):
                tracker.reset_track()
                print("Reset tracker prior.")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
