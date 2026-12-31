"""60 Hz OpenCV HSV ball tracker for the SO-101 Kendama benchmark.

Tracks a brightly taped ball (red, orange, or neon green) and estimates
2D image-plane / metric position and velocity: (x, y, vx, vy).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


# Preset HSV bounds (OpenCV ranges: H in [0, 179], S in [0, 255], V in [0, 255]).
# Red wraps around H=0/179 so presets use a list of (lower, upper) pairs.
HSV_PRESETS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "orange": [((5, 130, 100), (22, 255, 255))],
    "neon_green": [((35, 100, 90), (85, 255, 255))],
    "red": [((0, 130, 90), (10, 255, 255)), ((168, 130, 90), (179, 255, 255))],
}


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
    """Real-time OpenCV HSV blob tracker with EMA velocity smoothing."""

    def __init__(
        self,
        camera_index: int = 0,
        color: str = "orange",
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        meters_per_pixel: float = 0.001,
        min_radius_px: float = 5.0,
        vel_alpha: float = 0.5,
    ) -> None:
        if cv2 is None:
            raise ImportError("opencv-python (cv2) is not installed.")
        if color not in HSV_PRESETS:
            raise ValueError(f"Unknown color '{color}'. Choose from {list(HSV_PRESETS)}.")

        self.camera_index = camera_index
        self.hsv_ranges = HSV_PRESETS[color]
        self.width = width
        self.height = height
        self.fps = fps
        self.meters_per_pixel = meters_per_pixel
        self.min_radius_px = min_radius_px
        self.vel_alpha = vel_alpha

        self._cap = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._prev_state: BallState | None = None

    def open(self) -> None:
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._prev_state = None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "BallTracker":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def detect_in_frame(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> BallState:
        """Detect ball in a BGR image and update velocity estimate."""
        now = time.perf_counter() if timestamp is None else timestamp
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.hsv_ranges:
            mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_circle: tuple[float, float, float] | None = None
        if contours:
            largest = max(contours, key=cv2.contourArea)
            (cx, cy), radius = cv2.minEnclosingCircle(largest)
            if radius >= self.min_radius_px:
                best_circle = (float(cx), float(cy), float(radius))

        if best_circle is None:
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
        if self._prev_state is not None and self._prev_state.detected:
            dt = max(1e-4, now - self._prev_state.timestamp)
            raw_vx = (cx - self._prev_state.x_px) / dt
            raw_vy = (cy - self._prev_state.y_px) / dt
            a = self.vel_alpha
            vx_px = a * raw_vx + (1.0 - a) * self._prev_state.vx_px
            vy_px = a * raw_vy + (1.0 - a) * self._prev_state.vy_px

        # Convert image coordinates to right-handed metric frame (+x right, +y up).
        s = self.meters_per_pixel
        x_m = (cx - self.width * 0.5) * s
        y_m = (self.height * 0.5 - cy) * s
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

    def read(self) -> tuple[np.ndarray | None, BallState]:
        if self._cap is None:
            raise RuntimeError("BallTracker camera is not open. Call open() first.")
        ok, frame = self._cap.read()
        now = time.perf_counter()
        if not ok or frame is None:
            return None, BallState(False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, now)
        return frame, self.detect_in_frame(frame, timestamp=now)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live preview for HSV ball tracker")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--color", choices=list(HSV_PRESETS), default="orange")
    parser.add_argument("--mpp", type=float, default=0.001, help="Meters per pixel at cup plane")
    args = parser.parse_args()

    with BallTracker(camera_index=args.camera, color=args.color, meters_per_pixel=args.mpp) as tracker:
        print("Press 'q' to quit.")
        while True:
            frame, state = tracker.read()
            if frame is None:
                continue
            if state.detected:
                center = (int(state.x_px), int(state.y_px))
                cv2.circle(frame, center, int(state.radius_px), (0, 255, 0), 2)
                cv2.circle(frame, center, 3, (0, 0, 255), -1)
                label = f"x={state.x_m:+.3f}m y={state.y_m:+.3f}m vy={state.vy_m:+.2f}m/s"
                cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("SO-101 Ball Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
