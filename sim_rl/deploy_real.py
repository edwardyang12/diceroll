#!/usr/bin/env python3
"""Real-world 50 Hz Sim-to-Real deployment for Track 1 single-camera PPO policies.

Pipeline per 50 Hz step:
  1. Read SO-101 joint angles -> relative radians [pan, lift, elbow] + EMA velocity.
  2. Compute exact cup_center displacement via MuJoCo FK (identical to training sim).
  3. Read single 60 Hz webcam via OpenCV HSV BallTracker -> (ball_rel_h, ball_rel_z, vh, vz).
  4. Normalize 10D obs using saved VecNormalize stats -> PPO deterministic action.
  5. Send calibrated, velocity-capped action via SO101SafeRobot (with auto-leveled wrist).

Usage:
  # First verify camera calibration & signs without moving motors (--dry-run):
  python sim_rl\\deploy_real.py --port COM3 --model runs\\<run>\\best\\best_model.zip ^
      --vecnorm runs\\<run>\\best_vec_normalize.pkl --base-pose kendama_base_pose.json --dry-run

  # Live 20-trial benchmark evaluation:
  python sim_rl\\deploy_real.py --port COM3 --model runs\\<run>\\best\\best_model.zip ^
      --vecnorm runs\\<run>\\best_vec_normalize.pkl --base-pose kendama_base_pose.json --trials 20
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter, deque
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import mujoco
import numpy as np

from common.ball_tracker import HSV_PRESETS, VALID_BACKENDS, VALID_ROTATIONS, BallTracker
from common.robot_interface import (
    ACTIVE_KENDAMA_JOINTS,
    DEFAULT_ROBOT_ID,
    SO101SafeRobot,
    SafetyConfig,
    busy_sleep_until,
    load_pose_deg,
)
from sim_rl.env_kendama import DEFAULT_XML_PATH
from sim_rl.eval_sim import infer_obs_config


class MuJoCoCupFK:
    """Fast MuJoCo forward kinematics matching sim_rl/assets/kendama.xml exactly."""

    def __init__(self, xml_path: Path = DEFAULT_XML_PATH) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self._jnt_qpos_adr = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)])
            for j in (*ACTIVE_KENDAMA_JOINTS, "wrist_flex")
        ]
        self._cup_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cup_center")
        self._anchor_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "string_anchor_cup")

        # Reference cup center at qpos = 0
        self.base_cup_pos = self.cup_world_pos(np.zeros(3, dtype=np.float64))
        anchor_pos = self.data.site_xpos[self._anchor_site_id].copy()
        self.cup_center_to_anchor_z = float(self.base_cup_pos[2] - anchor_pos[2])

    def cup_world_pos(self, qpos_rel_rad: np.ndarray) -> np.ndarray:
        self.data.qpos[self._jnt_qpos_adr[0]] = float(qpos_rel_rad[0])
        self.data.qpos[self._jnt_qpos_adr[1]] = float(qpos_rel_rad[1])
        self.data.qpos[self._jnt_qpos_adr[2]] = float(qpos_rel_rad[2])
        self.data.qpos[self._jnt_qpos_adr[3]] = float(-(qpos_rel_rad[1] + qpos_rel_rad[2]))
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self._cup_site_id].copy()

    def cup_delta_world(self, qpos_rel_rad: np.ndarray) -> np.ndarray:
        return self.cup_world_pos(qpos_rel_rad) - self.base_cup_pos


class ObsNormalizer:
    """Lightweight obs normalizer reading SB3 VecNormalize pickle stats."""

    def __init__(self, vecnorm_path: Path | None) -> None:
        self.mean: np.ndarray | None = None
        self.var: np.ndarray | None = None
        self.epsilon: float = 1e-8
        self.clip_obs: float = 10.0

        if vecnorm_path is not None and vecnorm_path.is_file():
            with vecnorm_path.open("rb") as f:
                vn = pickle.load(f)
            self.mean = np.asarray(vn.obs_rms.mean, dtype=np.float32)
            self.var = np.asarray(vn.obs_rms.var, dtype=np.float32)
            self.epsilon = float(getattr(vn, "epsilon", 1e-8))
            self.clip_obs = float(getattr(vn, "clip_obs", 10.0))
            print(f"[Norm] Loaded VecNormalize obs_rms from {vecnorm_path} (dim={self.mean.shape[0]})")
        else:
            print("[Norm] Warning: no VecNormalize file loaded; using raw unnormalized observations.")

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        if self.mean is None or self.var is None:
            return obs.astype(np.float32)
        norm = (obs - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(norm, -self.clip_obs, self.clip_obs).astype(np.float32)


def calibrate_camera_plane(
    tracker: BallTracker,
    expected_drop_m: float,
    calib_file: Path,
    robot: SO101SafeRobot | None = None,
    fk: MuJoCoCupFK | None = None,
    base_pose_keys: dict[str, float] | None = None,
    base_active_deg: np.ndarray | None = None,
    joint_signs: np.ndarray | None = None,
    horiz_axis: int = 1,
    horiz_sign: float = 1.0,
) -> dict[str, float]:
    """2-click (+ optional 3rd panned cup click) webcam calibration."""
    clicks: list[tuple[int, int]] = []

    def _on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x, y))

    win = "Camera Calibration: 1=Cup Center, 2=Hanging Ball (ESC to cancel)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, _on_mouse)

    try:
        while len(clicks) < 2:
            frame, state = tracker.read()
            if frame is None:
                continue
            prompt = (
                "Click 1/2: CUP CENTER (at base pose)"
                if len(clicks) == 0
                else "Click 2/2: HANGING BALL CENTER"
            )
            cv2.putText(frame, prompt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if state.detected:
                cv2.circle(frame, (int(state.x_px), int(state.y_px)), int(state.radius_px), (0, 255, 0), 2)
            for idx, pt in enumerate(clicks):
                cv2.circle(frame, pt, 5, (0, 0, 255), -1)
                cv2.putText(frame, f"P{idx + 1}", (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                raise KeyboardInterrupt("Calibration cancelled by user.")
    finally:
        cv2.destroyWindow(win)

    cup_u0, cup_v0 = clicks[0]
    ball_u0, ball_v0 = clicks[1]
    raw_pixel_drop = float(ball_v0 - cup_v0)
    if raw_pixel_drop < 10.0:
        print(
            f"[Calib] WARNING: Hanging ball click (v={ball_v0}) is not below cup click (v={cup_v0}). "
            "Your camera image may be upside down — retry with --rotate 180 (or --flip-vert) and --recalibrate-camera!"
        )
    pixel_drop = max(10.0, raw_pixel_drop)
    meters_per_pixel = expected_drop_m / pixel_drop

    # Step 3: Auto-pan 45 deg to calibrate exact real lever-arm & camera perspective scale
    fk_horiz_scale = 1.0
    if (
        robot is not None
        and fk is not None
        and base_pose_keys is not None
        and base_active_deg is not None
        and joint_signs is not None
        and horiz_axis == 1
    ):
        pan_test_pose = dict(base_pose_keys)
        pan_delta_deg = 45.0 * float(joint_signs[0])
        pan_test_pose["shoulder_pan.pos"] = base_pose_keys["shoulder_pan.pos"] + pan_delta_deg
        print("[Calib] Panning 45 deg to calibrate FK horizontal scale...")
        robot.move_smooth(pan_test_pose, duration_s=0.9)
        time.sleep(0.15)

        joints = robot.get_joint_positions()
        cur_deg = np.array([joints[f"{j}.pos"] for j in ACTIVE_KENDAMA_JOINTS], dtype=np.float64)
        qpos_pan = np.deg2rad(cur_deg - base_active_deg) * joint_signs
        fk_h_pan = float(fk.cup_delta_world(qpos_pan)[horiz_axis])

        click3: list[tuple[int, int]] = []

        def _on_mouse3(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN and len(click3) < 1:
                click3.append((x, y))

        win3 = "Camera Calibration 3/3: Click PANNED CUP CENTER (ESC to skip)"
        cv2.namedWindow(win3)
        cv2.setMouseCallback(win3, _on_mouse3)
        try:
            while len(click3) < 1:
                frame, _ = tracker.read()
                if frame is None:
                    continue
                cv2.putText(
                    frame,
                    "Click 3/3: PANNED CUP CENTER (calibrates FK reach/perspective)",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 255),
                    2,
                )
                cv2.drawMarker(frame, (int(cup_u0), int(cup_v0)), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
                cv2.imshow(win3, frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        finally:
            cv2.destroyWindow(win3)
            robot.move_smooth(base_pose_keys, duration_s=0.9)

        if click3 and abs(fk_h_pan) > 0.02:
            cup_u_pan, _ = click3[0]
            actual_h_pan = horiz_sign * (float(cup_u_pan) - float(cup_u0)) * meters_per_pixel
            raw_scale = actual_h_pan / fk_h_pan
            if raw_scale < 0.0:
                print(
                    f"[Calib] WARNING: Panned cup moved opposite to FK (ratio={raw_scale:.2f})! "
                    "Check --joint-signs or --flip-horiz."
                )
            else:
                fk_horiz_scale = float(np.clip(raw_scale, 0.25, 1.75))
                print(
                    f"[Calib] Measured FK horizontal scale = {fk_horiz_scale:.3f} "
                    f"(actual={actual_h_pan * 100:+.1f} cm vs sim FK={fk_h_pan * 100:+.1f} cm)"
                )

    # Step 3b: Auto-pitch lift/elbow +12 deg (auto-leveled wrist) to calibrate vertical FK scale
    fk_vert_scale = 1.0
    if (
        robot is not None
        and fk is not None
        and base_pose_keys is not None
        and base_active_deg is not None
        and joint_signs is not None
    ):
        pitch_test_pose = dict(base_pose_keys)
        d_lift = 12.0 * float(joint_signs[1])
        d_elbow = 12.0 * float(joint_signs[2])
        pitch_test_pose["shoulder_lift.pos"] = base_pose_keys["shoulder_lift.pos"] + d_lift
        pitch_test_pose["elbow_flex.pos"] = base_pose_keys["elbow_flex.pos"] + d_elbow
        if "wrist_flex.pos" in pitch_test_pose:
            pitch_test_pose["wrist_flex.pos"] = base_pose_keys["wrist_flex.pos"] - (d_lift + d_elbow)
        print("[Calib] Pitching lift/elbow +12 deg to calibrate FK vertical scale...")
        robot.move_smooth(pitch_test_pose, duration_s=0.8)
        time.sleep(0.15)

        joints = robot.get_joint_positions()
        cur_deg = np.array([joints[f"{j}.pos"] for j in ACTIVE_KENDAMA_JOINTS], dtype=np.float64)
        qpos_pitch = np.deg2rad(cur_deg - base_active_deg) * joint_signs
        fk_z_pitch = float(fk.cup_delta_world(qpos_pitch)[2])

        click3b: list[tuple[int, int]] = []

        def _on_mouse3b(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN and len(click3b) < 1:
                click3b.append((x, y))

        win3b = "Camera Calibration 3b: Click PITCHED CUP CENTER (ESC to skip)"
        cv2.namedWindow(win3b)
        cv2.setMouseCallback(win3b, _on_mouse3b)
        try:
            while len(click3b) < 1:
                frame, _ts, _seq = tracker.read_frame()
                if frame is None:
                    continue
                cv2.putText(
                    frame,
                    "Click PITCHED CUP CENTER (calibrates FK vertical scale, ESC=skip)",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 0, 255),
                    2,
                )
                cv2.drawMarker(frame, (int(cup_u0), int(cup_v0)), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
                cv2.imshow(win3b, frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        finally:
            cv2.destroyWindow(win3b)
            robot.move_smooth(base_pose_keys, duration_s=0.8)

        if click3b and abs(fk_z_pitch) > 0.01:
            _, cup_v_pitch = click3b[0]
            actual_z_pitch = (float(cup_v0) - float(cup_v_pitch)) * meters_per_pixel
            raw_v_scale = actual_z_pitch / fk_z_pitch
            if raw_v_scale < 0.0:
                print(
                    f"[Calib] WARNING: Pitched cup moved vertically opposite to sim FK (ratio={raw_v_scale:.2f})! "
                    "Applying measured scale for visual/obs alignment, but consider matching kendama.xml to your base pose."
                )
            fk_vert_scale = float(np.clip(raw_v_scale, -1.5, 1.75))
            print(
                f"[Calib] Measured FK vertical scale = {fk_vert_scale:.3f} "
                f"(actual={actual_z_pitch * 100:+.1f} cm vs sim FK={fk_z_pitch * 100:+.1f} cm)"
            )

    # Step 4: Optional ignore zones (e.g. RGB PC case / monitor distractors)
    exclude_rects: list[list[int]] = []
    drag_start: list[tuple[int, int] | None] = [None]
    drag_cur: list[tuple[int, int] | None] = [None]

    def _on_mouse4(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag_start[0] = (x, y)
            drag_cur[0] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag_start[0] is not None:
            drag_cur[0] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag_start[0] is not None:
            x1, y1 = drag_start[0]
            if abs(x - x1) >= 8 and abs(y - y1) >= 8:
                exclude_rects.append([min(x1, x), min(y1, y), max(x1, x), max(y1, y)])
            drag_start[0] = None
            drag_cur[0] = None

    win4 = "Camera Calibration 4/4 (Optional): Drag ignore boxes (Enter=done, c=clear)"
    cv2.namedWindow(win4)
    cv2.setMouseCallback(win4, _on_mouse4)
    try:
        while True:
            frame, _ts, _seq = tracker.read_frame()
            if frame is None:
                continue
            cv2.putText(
                frame,
                "Optional: Drag boxes over RGB PC / distractors (Enter=done, c=clear)",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                2,
            )
            for x1, y1, x2, y2 in exclude_rects:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            if drag_start[0] is not None and drag_cur[0] is not None:
                cv2.rectangle(frame, drag_start[0], drag_cur[0], (0, 165, 255), 2)
            cv2.imshow(win4, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (13, 32, 27):  # Enter, Space, or Esc
                break
            if key == ord("c"):
                exclude_rects.clear()
    finally:
        cv2.destroyWindow(win4)

    calib = {
        "cup_u0": float(cup_u0),
        "cup_v0": float(cup_v0),
        "ball_u0": float(ball_u0),
        "ball_v0": float(ball_v0),
        "expected_drop_m": float(expected_drop_m),
        "meters_per_pixel": float(meters_per_pixel),
        "fk_horiz_scale": float(fk_horiz_scale),
        "fk_vert_scale": float(fk_vert_scale),
        "rotate": int(tracker.rotate),
        "flip_h": bool(tracker.flip_h),
        "flip_v": bool(tracker.flip_v),
        "exclude_rects": exclude_rects,
    }
    calib_file.write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Calib] Saved {calib_file}: cup=({cup_u0}, {cup_v0}), "
        f"scale={meters_per_pixel * 1000.0:.3f} mm/px, "
        f"fk_horiz_scale={fk_horiz_scale:.3f}, fk_vert_scale={fk_vert_scale:.3f}"
    )
    return calib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy Track 1 single-camera PPO policy on SO-101")
    parser.add_argument("--port", type=str, default="COM3")
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID)
    parser.add_argument("--model", type=Path, required=True, help="Path to trained SB3 PPO .zip")
    parser.add_argument("--vecnorm", type=Path, default=None, help="Path to VecNormalize .pkl")
    parser.add_argument("--base-pose", type=Path, required=True, help="Path to kendama_base_pose.json")
    parser.add_argument("--base-pose-key", type=str, default=None)
    parser.add_argument("--obs-mode", choices=["front_2d", "side_2d"], default=None)
    parser.add_argument("--history-len", type=int, default=None, help="Auto-inferred from run_config.json if omitted")
    parser.add_argument("--max-speed-deg-s", type=float, default=None, help="Auto-inferred from run_config.json if omitted")
    parser.add_argument("--pitch-limit-deg", type=float, default=None, help="Auto-inferred from run_config.json if omitted")

    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--backend", choices=list(VALID_BACKENDS), default="auto", help="OpenCV camera backend (auto prefers MSMF for higher FPS)")
    parser.add_argument("--width", type=int, default=640, help="Requested camera width")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height")
    parser.add_argument("--color", choices=list(HSV_PRESETS), default="orange", help="Ball color preset")
    parser.add_argument(
        "--exposure",
        type=float,
        default=None,
        help="Optional manual webcam exposure (on this webcam: -5 or -4 unlocks true 30 FPS & cuts motion blur)",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=None,
        help="Optional manual webcam gain (e.g. 255 to brighten short --exposure)",
    )
    parser.add_argument(
        "--digital-gain",
        type=float,
        default=1.0,
        help="Fast software brightness multiplier (e.g. 2.0-2.5) that preserves hue/saturation at 30 FPS",
    )
    parser.add_argument(
        "--no-bg-sub",
        action="store_true",
        help="Disable automatic 1.5s pre-trial background distractor learning",
    )
    parser.add_argument(
        "--exclude-rect",
        action="append",
        default=[],
        help="Optional ignore box x1,y1,x2,y2 (repeatable, e.g. --exclude-rect 440,360,640,480)",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=list(VALID_ROTATIONS),
        default=0,
        help="Rotate camera frames clockwise in degrees (use 180 if camera is upside down)",
    )
    parser.add_argument("--mirror-frame", action="store_true", help="Mirror camera frames horizontally before tracking/display")
    parser.add_argument("--flip-vert", action="store_true", help="Flip camera frames vertically before tracking/display")
    parser.add_argument("--string-length", type=float, default=0.277, help="Physical string length (m; 0.277 m -> 32 cm cup-to-ball center)")
    parser.add_argument("--camera-calib", type=Path, default=Path("camera_calib.json"))
    parser.add_argument("--recalibrate-camera", action="store_true")
    parser.add_argument("--flip-horiz", action="store_true", help="Negate camera horizontal axis if mounted opposite")
    parser.add_argument(
        "--joint-signs",
        type=str,
        default="-1,1,1",
        help="Comma-separated sign multipliers (+1 or -1) for [pan, lift, elbow] sim-to-real alignment (SO-101 default: -1,1,1)",
    )

    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds per trial")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true", help="Read sensors & print actions without moving servos")
    parser.add_argument("--show-preview", action="store_true", help="Show OpenCV tracking preview window")
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path("runs/real_videos"),
        help="Directory to save per-trial MP4 replay videos (buffered in RAM to avoid 50 Hz loop jitter)",
    )
    parser.add_argument("--no-record-video", action="store_true", help="Disable MP4 replay video capture")
    return parser.parse_args()


def save_trial_video(frames: list[np.ndarray], duration_s: float, out_path: Path) -> None:
    """Encode buffered HUD frames to MP4 at the true measured loop FPS."""
    if not frames:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fps = float(np.clip(len(frames) / max(0.1, duration_s), 5.0, 60.0))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for f in frames:
            writer.write(f)
    finally:
        writer.release()
    print(f"[Video] Saved replay to {out_path} ({len(frames)} frames @ {fps:.1f} FPS)")


def main() -> None:
    args = parse_args()
    from stable_baselines3 import PPO

    obs_mode, history_len, max_speed_deg_s, pitch_limit_deg = infer_obs_config(
        args.model, args.obs_mode, args.history_len, args.max_speed_deg_s, args.pitch_limit_deg
    )
    if obs_mode not in ("front_2d", "side_2d"):
        raise ValueError(
            f"deploy_real.py requires a single-camera policy (front_2d or side_2d), "
            f"but resolved obs_mode='{obs_mode}'."
        )
    horiz_axis = 1 if obs_mode == "front_2d" else 0
    horiz_sign = -1.0 if args.flip_horiz else 1.0
    joint_signs = np.array([float(x) for x in args.joint_signs.split(",")], dtype=np.float64)
    if joint_signs.shape != (3,):
        raise ValueError("--joint-signs must have 3 comma-separated values for [pan, lift, elbow].")

    # Auto-locate VecNormalize stats if omitted
    vecnorm_path = args.vecnorm
    if vecnorm_path is None:
        for cand in (
            args.model.parent / "best_vec_normalize.pkl",
            args.model.parent.parent / "best_vec_normalize.pkl",
            args.model.parent / "vec_normalize.pkl",
            args.model.parent.parent / "vec_normalize.pkl",
        ):
            if cand.is_file():
                vecnorm_path = cand
                break

    model = PPO.load(str(args.model), device="cpu")
    normalizer = ObsNormalizer(vecnorm_path)
    fk = MuJoCoCupFK(DEFAULT_XML_PATH)
    base_pose_by_name = load_pose_deg(args.base_pose, pose_key=args.base_pose_key)
    base_pose_keys = {f"{k}.pos": v for k, v in base_pose_by_name.items()}
    base_active_deg = np.array([base_pose_by_name[j] for j in ACTIVE_KENDAMA_JOINTS], dtype=np.float64)

    print(
        f"[Deploy] obs_mode={obs_mode}, history_len={history_len}, "
        f"max_speed={max_speed_deg_s:.0f} deg/s, pitch_limit=+/-{pitch_limit_deg:.0f} deg, "
        f"dry_run={args.dry_run}, joint_signs={joint_signs.tolist()}"
    )

    safety = SafetyConfig.from_calibration(
        robot_id=args.robot_id,
        control_hz=args.hz,
        max_speed_deg_s=max_speed_deg_s,
        hw_max_relative_target_deg=40.0,
    )
    # Match trained sim excursion envelope around base_pose: pan +/-55 deg, lift/elbow +/-pitch_limit_deg
    pan_lo, pan_hi = safety.joint_limits_deg["shoulder_pan"]
    b_pan = base_pose_by_name["shoulder_pan"]
    safety.joint_limits_deg["shoulder_pan"] = (max(pan_lo, b_pan - 55.0), min(pan_hi, b_pan + 55.0))
    for pj in ("shoulder_lift", "elbow_flex"):
        cal_lo, cal_hi = safety.joint_limits_deg[pj]
        b = base_pose_by_name[pj]
        safety.joint_limits_deg[pj] = (max(cal_lo, b - pitch_limit_deg), min(cal_hi, b + pitch_limit_deg))
    outcomes: Counter[str] = Counter()
    dt = 1.0 / args.hz
    steps_per_trial = int(round(args.duration * args.hz))

    with SO101SafeRobot(port=args.port, robot_id=args.robot_id, safety=safety) as robot, BallTracker(
        camera_index=args.camera,
        color=args.color,
        width=args.width,
        height=args.height,
        fps=60,
        rotate=args.rotate,
        flip_h=args.mirror_frame,
        flip_v=args.flip_vert,
        exposure=args.exposure,
        gain=args.gain,
        digital_gain=args.digital_gain,
        backend=args.backend,
    ) as tracker:
        print(f"[Camera] Opened index={args.camera} via {tracker.backend_used.upper()} ({args.width}x{args.height})")
        robot.set_base_pose(base_pose_keys)
        if not args.dry_run:
            print("Moving smoothly to exact kendama base pose...")
            robot.move_smooth(base_pose_keys, duration_s=1.2)
            # Re-anchor _last_cmd to the exact configured pose (prevents drift across trials)
            robot._last_cmd = dict(base_pose_keys)

        session_ts = int(time.time())
        record_video = not args.no_record_video

        expected_drop_m = fk.cup_center_to_anchor_z + args.string_length
        if args.recalibrate_camera or not args.camera_calib.is_file():
            calib = calibrate_camera_plane(
                tracker,
                expected_drop_m,
                args.camera_calib,
                robot=(None if args.dry_run else robot),
                fk=fk,
                base_pose_keys=base_pose_keys,
                base_active_deg=base_active_deg,
                joint_signs=joint_signs,
                horiz_axis=horiz_axis,
                horiz_sign=horiz_sign,
            )
        else:
            calib = json.loads(args.camera_calib.read_text(encoding="utf-8"))
            print(
                f"[Calib] Loaded {args.camera_calib} "
                f"(scale={calib['meters_per_pixel'] * 1000.0:.3f} mm/px, "
                f"fk_horiz_scale={calib.get('fk_horiz_scale', 1.0):.3f}, "
                f"fk_vert_scale={calib.get('fk_vert_scale', 1.0):.3f})"
            )
            saved_orient = (
                int(calib.get("rotate", 0)),
                bool(calib.get("flip_h", False)),
                bool(calib.get("flip_v", False)),
            )
            cur_orient = (int(args.rotate), bool(args.mirror_frame), bool(args.flip_vert))
            if saved_orient != cur_orient:
                print(
                    f"[Calib] WARNING: saved orientation {saved_orient} != current {cur_orient}. "
                    "Re-run with --recalibrate-camera to update cup/ball pixel calibration."
                )

        cup_u0 = float(calib["cup_u0"])
        cup_v0 = float(calib["cup_v0"])
        ball_u0 = float(calib.get("ball_u0", cup_u0))
        ball_v0 = float(calib.get("ball_v0", cup_v0 + expected_drop_m / max(1e-6, float(calib["meters_per_pixel"]))))
        mpp = float(calib["meters_per_pixel"])
        fk_horiz_scale = float(calib.get("fk_horiz_scale", 1.0))
        fk_vert_scale = float(calib.get("fk_vert_scale", 1.0))
        tracker.meters_per_pixel = mpp
        max_tether_px = (expected_drop_m + 0.12) / max(1e-6, mpp)

        rects: list[tuple[int, int, int, int]] = [
            (int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in calib.get("exclude_rects", []) if len(r) == 4
        ]
        for spec in args.exclude_rect:
            parts = [int(v.strip()) for v in spec.split(",")]
            if len(parts) != 4:
                raise ValueError(f"Invalid --exclude-rect '{spec}'; expected x1,y1,x2,y2.")
            rects.append((parts[0], parts[1], parts[2], parts[3]))
        if rects:
            tracker.set_exclude_rects(rects)
            print(f"[Tracker] Active ignore boxes: {rects}")

        if not args.no_bg_sub:
            print("[Tracker] Learning static & flickering background distractors (1.5s, keep ball hanging still)...")
            n_bg = tracker.capture_background(duration_s=1.5, protect_circle=(ball_u0, ball_v0, 44.0))
            print(
                f"[Tracker] Background learned from {n_bg} frames "
                f"(camera ~{tracker.camera_fps:.1f} FPS, ball protected at ({ball_u0:.0f},{ball_v0:.0f}))."
            )

        for trial in range(1, args.trials + 1):
            print(f"\n[Trial {trial}/{args.trials}] Position ball hanging still.")
            input("Press Enter to start 50 Hz RL control (Ctrl+C to abort)...")

            if not args.dry_run:
                robot._last_cmd = dict(base_pose_keys)
            tracker.reset_track(prior_px=(ball_u0, ball_v0))
            prev_qpos = np.zeros(3, dtype=np.float64)
            qvel = np.zeros(3, dtype=np.float64)
            prev_action = np.zeros(3, dtype=np.float32)
            obs_history: deque[np.ndarray] = deque(maxlen=max(1, history_len))
            last_ball_rel = np.array([0.0, -expected_drop_m], dtype=np.float64)
            recorded_frames: list[np.ndarray] = []
            det_steps = 0
            t_start = time.perf_counter()
            prev_step_t = t_start

            for step in range(steps_per_trial):
                step_now = time.perf_counter()
                joints = robot.get_joint_positions()
                cur_deg = np.array([joints[f"{j}.pos"] for j in ACTIVE_KENDAMA_JOINTS], dtype=np.float64)
                qpos = np.deg2rad(cur_deg - base_active_deg) * joint_signs

                if step > 0:
                    step_dt = float(np.clip(step_now - prev_step_t, 0.005, 0.1))
                    raw_qvel = (qpos - prev_qpos) / step_dt
                    qvel = 0.5 * raw_qvel + 0.5 * qvel
                prev_qpos = qpos
                prev_step_t = step_now

                cup_delta = fk.cup_delta_world(qpos)
                cup_h_m = float(cup_delta[horiz_axis]) * fk_horiz_scale
                cup_z_m = float(cup_delta[2]) * fk_vert_scale
                fk_u = cup_u0 + horiz_sign * cup_h_m / mpp
                fk_v = cup_v0 - cup_z_m / mpp

                frame, ball = tracker.read(cup_px=(fk_u, fk_v), max_tether_px=max_tether_px)

                if ball.detected:
                    det_steps += 1
                    ball_h_m = horiz_sign * (ball.x_px - cup_u0) * mpp
                    ball_z_m = (cup_v0 - ball.y_px) * mpp
                    ball_rel_h = ball_h_m - cup_h_m
                    ball_rel_z = ball_z_m - cup_z_m
                    last_ball_rel = np.array([ball_rel_h, ball_rel_z], dtype=np.float64)
                    ball_vh_m = horiz_sign * ball.vx_px * mpp
                    ball_vz_m = -ball.vy_px * mpp
                else:
                    ball_rel_h, ball_rel_z = float(last_ball_rel[0]), float(last_ball_rel[1])
                    ball_vh_m, ball_vz_m = 0.0, 0.0

                if history_len > 1:
                    pos_frame = np.array(
                        [
                            qpos[0],
                            qpos[1],
                            qpos[2],
                            prev_action[0],
                            prev_action[1],
                            prev_action[2],
                            ball_rel_h,
                            ball_rel_z,
                        ],
                        dtype=np.float32,
                    )
                    if len(obs_history) == 0:
                        for _ in range(history_len):
                            obs_history.append(pos_frame.copy())
                    else:
                        obs_history.append(pos_frame)
                    obs = np.concatenate(list(obs_history)).astype(np.float32)
                else:
                    obs = np.array(
                        [
                            qpos[0],
                            qpos[1],
                            qpos[2],
                            qvel[0],
                            qvel[1],
                            qvel[2],
                            ball_rel_h,
                            ball_rel_z,
                            ball_vh_m,
                            ball_vz_m,
                        ],
                        dtype=np.float32,
                    )
                norm_obs = normalizer.normalize(obs)
                action, _ = model.predict(norm_obs, deterministic=True)
                prev_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
                robot_action = prev_action.astype(np.float64) * joint_signs

                if args.dry_run:
                    if step % 10 == 0:
                        print(
                            f"  [dry] t={step * dt:4.2f}s det={int(ball.detected)} "
                            f"rel=({ball_rel_h:+.3f},{ball_rel_z:+.3f})m "
                            f"vel=({ball_vh_m:+.2f},{ball_vz_m:+.2f})m/s "
                            f"act=({robot_action[0]:+.2f},{robot_action[1]:+.2f},{robot_action[2]:+.2f})"
                        )
                else:
                    robot.send_normalized_delta(robot_action.tolist())

                if (args.show_preview or record_video) and frame is not None:
                    vis = frame.copy() if record_video else frame
                    # Static base cup crosshair (cyan) + live FK-predicted cup center (magenta)
                    cv2.drawMarker(
                        vis,
                        (int(cup_u0), int(cup_v0)),
                        (255, 255, 0),
                        cv2.MARKER_CROSS,
                        14,
                        2,
                    )
                    cv2.drawMarker(
                        vis,
                        (int(round(fk_u)), int(round(fk_v))),
                        (255, 0, 255),
                        cv2.MARKER_TILTED_CROSS,
                        14,
                        2,
                    )
                    t_now = time.perf_counter() - t_start
                    if ball.detected:
                        cv2.circle(vis, (int(ball.x_px), int(ball.y_px)), int(ball.radius_px), (0, 255, 0), 2)
                        status_txt = f"t={t_now:4.2f}s DET rel=({ball_rel_h:+.3f},{ball_rel_z:+.3f})m"
                        status_col = (0, 255, 0)
                    else:
                        status_txt = f"t={t_now:4.2f}s NO BALL DETECTED"
                        status_col = (0, 0, 255)
                    act_txt = f"act=({robot_action[0]:+.2f},{robot_action[1]:+.2f},{robot_action[2]:+.2f}) vel=({ball_vh_m:+.2f},{ball_vz_m:+.2f})"
                    cv2.putText(vis, status_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3)
                    cv2.putText(vis, status_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_col, 2)
                    cv2.putText(vis, act_txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
                    cv2.putText(vis, act_txt, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                    if record_video:
                        recorded_frames.append(vis)
                    if args.show_preview:
                        cv2.imshow("SO-101 Real RL Deploy", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                busy_sleep_until(t_start + (step + 1) * dt)

            trial_elapsed = time.perf_counter() - t_start
            print(
                f"[Trial {trial}] Loop: {steps_per_trial / max(1e-3, trial_elapsed):.1f} Hz "
                f"(cam ~{tracker.camera_fps:.1f} FPS), ball detected {det_steps}/{steps_per_trial} "
                f"({100.0 * det_steps / max(1, steps_per_trial):.1f}%)"
            )
            if not args.dry_run:
                robot.move_smooth(base_pose_keys, duration_s=1.2)
                robot._last_cmd = dict(base_pose_keys)

            if record_video and recorded_frames:
                tag = "dry" if args.dry_run else f"trial_{trial:02d}"
                video_out = args.video_dir / f"real_{session_ts}_{tag}.mp4"
                save_trial_video(recorded_frames, trial_elapsed, video_out)

            if args.dry_run:
                break

            res = input("Outcome? [c=catch, s=short_of_rim, r=rim_bounce, m=mistimed, q=quit]: ").strip().lower()
            if res == "q":
                break
            label = {"c": "catch", "s": "short_of_rim", "r": "rim_bounce", "m": "mistimed_intercept"}.get(res, res)
            outcomes[label] += 1

    if args.show_preview:
        cv2.destroyAllWindows()

    total = sum(outcomes.values())
    if total > 0:
        catches = outcomes["catch"]
        print("\n=== TRACK 1 REAL-WORLD EVALUATION SUMMARY ===")
        print(f"Catch Success Rate: {catches}/{total} ({100.0 * catches / total:.1f}%)")
        print("Failure Breakdown :", dict(outcomes))


if __name__ == "__main__":
    main()
