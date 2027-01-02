"""50 Hz busy-wait SO-101 robot wrapper with LeRobot calibration-based safety guardrails."""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

try:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    try:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    except ImportError:  # Allows importing calibration/safety helpers on sim-only machines
        SO101Follower = None  # type: ignore[assignment]
        SO101FollowerConfig = None  # type: ignore[assignment]


DEFAULT_ROBOT_ID = "my_awesome_follower_arm"
STS3215_MAX_RES = 4095  # 12-bit encoder (2**12 - 1), matches LeRobot MotorsBusBase.resolution() - 1

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
JOINT_KEYS = tuple(f"{j}.pos" for j in JOINT_NAMES)
ACTIVE_KENDAMA_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex")

# Fallback soft limits (degrees) used only if no calibration file is found.
DEFAULT_JOINT_LIMITS_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-100.0, 100.0),
    "shoulder_lift": (-90.0, 90.0),
    "elbow_flex": (-85.0, 85.0),
    "wrist_flex": (-85.0, 85.0),
    "wrist_roll": (-135.0, 135.0),
    "gripper": (0.0, 100.0),
}

# Conservative task-level relative excursions around the kendama starting pose (degrees).
DEFAULT_TASK_EXCURSION_DEG: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-75.0, 75.0),
    "shoulder_lift": (-43.0, 43.0),
    "elbow_flex": (-43.0, 43.0),
    "wrist_flex": (-85.0, 85.0),
}


def busy_sleep_until(target_time: float) -> None:
    """Sub-millisecond busy-wait to avoid Windows time.sleep (~15.6 ms) jitter."""
    while time.perf_counter() < target_time:
        pass


def find_calibration_file(
    robot_id: str = DEFAULT_ROBOT_ID,
    calibration_path: str | Path | None = None,
) -> Path | None:
    """Locate a LeRobot SO-101 calibration JSON file on disk."""
    if calibration_path is not None:
        p = Path(calibration_path).expanduser()
        return p if p.is_file() else None

    cache_root = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots"
    candidates = [
        cache_root / "so_follower" / f"{robot_id}.json",
        cache_root / "so101_follower" / f"{robot_id}.json",
        cache_root / "so100_follower" / f"{robot_id}.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_calibrated_joint_limits_deg(
    robot_id: str = DEFAULT_ROBOT_ID,
    margin_deg: float = 8.0,
    calibration_path: str | Path | None = None,
    strict: bool = False,
) -> tuple[dict[str, tuple[float, float]], Path | None]:
    """Convert a LeRobot SO-101 calibration JSON into safe software joint limits (degrees).

    Matches LeRobot's `MotorNormMode.DEGREES` conversion exactly:
        mid = (range_min + range_max) / 2
        deg = (raw - mid) * 360 / 4095
    and shrinks each joint's span inward by `margin_deg` to prevent hard-stop impacts.
    Note: LeRobot's `_unnormalize()` does not clamp in DEGREES mode, so software clamping
    against these bounds is critical.
    """
    cal_file = find_calibration_file(robot_id=robot_id, calibration_path=calibration_path)
    if cal_file is None:
        msg = (
            f"LeRobot calibration file for robot id '{robot_id}' not found; "
            "falling back to DEFAULT_JOINT_LIMITS_DEG."
        )
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
        return dict(DEFAULT_JOINT_LIMITS_DEG), None

    raw_cal = json.loads(cal_file.read_text(encoding="utf-8"))
    limits: dict[str, tuple[float, float]] = {}

    for joint in JOINT_NAMES:
        if joint not in raw_cal:
            limits[joint] = DEFAULT_JOINT_LIMITS_DEG[joint]
            continue

        if joint == "gripper":
            # SOFollower configures gripper in MotorNormMode.RANGE_0_100
            limits[joint] = (0.0, 100.0)
            continue

        entry = raw_cal[joint]
        r_min = float(entry["range_min"])
        r_max = float(entry["range_max"])
        if r_max <= r_min:
            raise ValueError(f"Invalid calibration for '{joint}' in {cal_file}: {r_min}..{r_max}")

        half_span_deg = ((r_max - r_min) * 0.5) * 360.0 / STS3215_MAX_RES
        safe_half = half_span_deg - float(margin_deg)
        if safe_half <= 0.0:
            raise ValueError(
                f"margin_deg={margin_deg} exceeds calibrated half-span {half_span_deg:.1f} deg "
                f"for joint '{joint}'."
            )
        limits[joint] = (-safe_half, safe_half)

    return limits, cal_file


def load_pose_deg(pose_path: str | Path, pose_key: str | None = None) -> dict[str, float]:
    """Load a joint pose dict (in degrees) from JSON.

    Supports either a flat `{joint.pos: deg}` dict or a multi-pose JSON like `carry1_poses.json`
    (selecting `pose_key`, or `"kendama_home"` / `"home"` / first entry).
    """
    data = json.loads(Path(pose_path).read_text(encoding="utf-8"))
    if any(k.endswith(".pos") or k in JOINT_NAMES for k in data):
        pose = data
    else:
        key = pose_key
        if key is None:
            for candidate in ("kendama_home", "home"):
                if candidate in data:
                    key = candidate
                    break
            else:
                key = next(iter(data))
        pose = data[key]

    normalized: dict[str, float] = {}
    for joint in JOINT_NAMES:
        if f"{joint}.pos" in pose:
            normalized[joint] = float(pose[f"{joint}.pos"])
        elif joint in pose:
            normalized[joint] = float(pose[joint])
    return normalized


def compute_relative_joint_limits_deg(
    calibrated_limits_deg: dict[str, tuple[float, float]],
    base_pose_deg: dict[str, float] | None = None,
    task_excursion_deg: dict[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute safe relative joint offsets around `base_pose_deg` intersected with calibrated limits."""
    base = base_pose_deg or {}
    excursions = task_excursion_deg if task_excursion_deg is not None else DEFAULT_TASK_EXCURSION_DEG
    rel_limits: dict[str, tuple[float, float]] = {}

    for joint, (abs_lo, abs_hi) in calibrated_limits_deg.items():
        b = float(base.get(joint, base.get(f"{joint}.pos", 0.0)))
        rel_lo = abs_lo - b
        rel_hi = abs_hi - b

        if joint in excursions:
            t_lo, t_hi = excursions[joint]
            rel_lo = max(rel_lo, t_lo)
            rel_hi = min(rel_hi, t_hi)

        if rel_lo > rel_hi:
            raise ValueError(
                f"Base pose {b:.1f} deg for '{joint}' is outside safe calibrated limits "
                f"[{abs_lo:.1f}, {abs_hi:.1f}] deg."
            )
        rel_limits[joint] = (rel_lo, rel_hi)

    return rel_limits


@dataclass
class SafetyConfig:
    """Physical envelope limits validated on SO-101 (Feetech STS3215 servos)."""

    control_hz: float = 50.0
    max_speed_deg_s: float = 270.0  # ~45 RPM STS3215 speed cap
    margin_deg: float = 8.0         # Inward buffer from calibrated range_min/range_max
    hw_max_relative_target_deg: float | None = 15.0  # LeRobot hardware jump backstop
    joint_limits_deg: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_JOINT_LIMITS_DEG)
    )
    auto_level_wrist: bool = True

    @property
    def dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def max_step_deg(self) -> float:
        return self.max_speed_deg_s * self.dt

    @classmethod
    def from_calibration(
        cls,
        robot_id: str = DEFAULT_ROBOT_ID,
        margin_deg: float = 8.0,
        calibration_path: str | Path | None = None,
        strict: bool = False,
        **kwargs,
    ) -> "SafetyConfig":
        limits, _ = load_calibrated_joint_limits_deg(
            robot_id=robot_id,
            margin_deg=margin_deg,
            calibration_path=calibration_path,
            strict=strict,
        )
        return cls(margin_deg=margin_deg, joint_limits_deg=limits, **kwargs)


class SO101SafeRobot:
    """Safety and timing wrapper around LeRobot's SO101Follower using calibrated limits."""

    def __init__(
        self,
        port: str = "COM3",
        robot_id: str = DEFAULT_ROBOT_ID,
        safety: SafetyConfig | None = None,
        calibration_path: str | Path | None = None,
    ) -> None:
        if SO101Follower is None or SO101FollowerConfig is None:
            raise ImportError(
                "lerobot is not installed. Install lerobot to connect to the SO-101 hardware."
            )
        self.robot_id = robot_id
        self.safety = safety or SafetyConfig.from_calibration(
            robot_id=robot_id,
            calibration_path=calibration_path,
        )
        cfg = SO101FollowerConfig(
            port=port,
            id=robot_id,
            use_degrees=True,
            max_relative_target=self.safety.hw_max_relative_target_deg,
        )
        self.robot = SO101Follower(cfg)
        self._last_cmd: dict[str, float] | None = None
        self._base_pose: dict[str, float] | None = None

    def connect(self) -> dict[str, float]:
        self.robot.connect()
        pose = self.get_joint_positions()
        self._last_cmd = dict(pose)
        self._base_pose = dict(pose)
        return pose

    def disconnect(self) -> None:
        self.robot.disconnect()

    def __enter__(self) -> "SO101SafeRobot":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()

    def get_joint_positions(self) -> dict[str, float]:
        obs = self.robot.get_observation()
        return {k: float(obs[k]) for k in JOINT_KEYS if k in obs}

    def set_base_pose(self, pose: dict[str, float]) -> dict[str, float]:
        """Set the reference base pose explicitly (e.g. from kendama_base_pose.json) without drift."""
        self._base_pose = {k: float(v) for k, v in pose.items()}
        return dict(self._base_pose)

    def record_base_pose(self) -> dict[str, float]:
        self._base_pose = self.get_joint_positions()
        self._last_cmd = dict(self._base_pose)
        return dict(self._base_pose)

    @property
    def base_pose(self) -> dict[str, float]:
        if self._base_pose is None:
            return self.record_base_pose()
        return dict(self._base_pose)

    def clip_action(
        self,
        target: dict[str, float],
        apply_auto_level: bool = True,
    ) -> dict[str, float]:
        """Clamp joint targets to calibrated limits, wrist headroom, and 50 Hz speed cap."""
        ref = self._last_cmd or self.get_joint_positions()
        clipped: dict[str, float] = dict(ref)
        max_delta = self.safety.max_step_deg

        for joint in JOINT_NAMES:
            key = f"{joint}.pos"
            if key not in target:
                continue
            val = float(target[key])
            lo, hi = self.safety.joint_limits_deg.get(joint, (-180.0, 180.0))
            val = max(lo, min(hi, val))
            prev = ref.get(key, val)
            delta = max(-max_delta, min(max_delta, val - prev))
            clipped[key] = prev + delta

        if apply_auto_level and self.safety.auto_level_wrist and self._base_pose is not None:
            d_lift = clipped["shoulder_lift.pos"] - self._base_pose["shoulder_lift.pos"]
            d_elbow = clipped["elbow_flex.pos"] - self._base_pose["elbow_flex.pos"]
            wrist_target = self._base_pose["wrist_flex.pos"] - (d_lift + d_elbow)
            lo, hi = self.safety.joint_limits_deg.get("wrist_flex", (-85.0, 85.0))
            wrist_target = max(lo, min(hi, wrist_target))
            prev_w = ref.get("wrist_flex.pos", wrist_target)
            clipped["wrist_flex.pos"] = prev_w + max(
                -max_delta, min(max_delta, wrist_target - prev_w)
            )

        return clipped

    def send_action(
        self,
        target: dict[str, float],
        apply_auto_level: bool = True,
    ) -> dict[str, float]:
        safe_cmd = self.clip_action(target, apply_auto_level=apply_auto_level)
        sent = self.robot.send_action(safe_cmd)
        # Sync _last_cmd to what LeRobot actually sent so hardware clamping never causes integrator windup.
        if isinstance(sent, dict):
            self._last_cmd = {k: float(sent.get(k, v)) for k, v in safe_cmd.items()}
        else:
            self._last_cmd = safe_cmd
        return dict(self._last_cmd)

    def send_normalized_delta(self, action_norm: list[float] | tuple[float, ...]) -> dict[str, float]:
        """Map a 3D RL action in [-1, 1] to velocity-capped [pan, lift, elbow] targets."""
        ref = self._last_cmd or self.get_joint_positions()
        target = dict(ref)
        for idx, joint in enumerate(ACTIVE_KENDAMA_JOINTS):
            a = max(-1.0, min(1.0, float(action_norm[idx])))
            key = f"{joint}.pos"
            target[key] = ref[key] + a * self.safety.max_step_deg
        return self.send_action(target, apply_auto_level=True)

    def move_smooth(self, target: dict[str, float], duration_s: float = 0.75) -> None:
        """Linearly interpolate all 6 joints directly to `target` without auto-level drift."""
        start = self.get_joint_positions()
        self._last_cmd = dict(start)
        steps = max(1, int(round(duration_s * self.safety.control_hz)))
        dt = self.safety.dt
        t0 = time.perf_counter()

        for i in range(1, steps + 1):
            alpha = i / steps
            interp = {
                k: start[k] + alpha * (target.get(k, start[k]) - start[k])
                for k in start
            }
            self.send_action(interp, apply_auto_level=False)
            busy_sleep_until(t0 + i * dt)

        # Hold final exact target briefly so servos finish settling into the pose
        for j in range(1, 6):
            self.send_action(target, apply_auto_level=False)
            busy_sleep_until(t0 + (steps + j) * dt)

    def return_to_base(self, duration_s: float = 0.6) -> None:
        if self._base_pose is not None:
            self.move_smooth(self._base_pose, duration_s=duration_s)


def deg_to_rad(deg: float) -> float:
    return math.radians(deg)


def rad_to_deg(rad: float) -> float:
    return math.degrees(rad)
