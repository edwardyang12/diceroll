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

from common.ball_tracker import HSV_PRESETS, BallTracker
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
) -> dict[str, float]:
    """2-click webcam calibration: click cup center, then hanging ball center."""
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
    pixel_drop = max(10.0, float(ball_v0 - cup_v0))
    meters_per_pixel = expected_drop_m / pixel_drop

    calib = {
        "cup_u0": float(cup_u0),
        "cup_v0": float(cup_v0),
        "ball_u0": float(ball_u0),
        "ball_v0": float(ball_v0),
        "expected_drop_m": float(expected_drop_m),
        "meters_per_pixel": float(meters_per_pixel),
    }
    calib_file.write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Calib] Saved {calib_file}: cup=({cup_u0}, {cup_v0}), "
        f"scale={meters_per_pixel * 1000.0:.3f} mm/px"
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
    parser.add_argument("--color", choices=list(HSV_PRESETS), default="orange", help="Ball tape color")
    parser.add_argument("--string-length", type=float, default=0.25, help="Physical string length (m)")
    parser.add_argument("--camera-calib", type=Path, default=Path("camera_calib.json"))
    parser.add_argument("--recalibrate-camera", action="store_true")
    parser.add_argument("--flip-horiz", action="store_true", help="Negate camera horizontal axis if mounted opposite")
    parser.add_argument(
        "--joint-signs",
        type=str,
        default="1,1,1",
        help="Comma-separated sign multipliers (+1 or -1) for [pan, lift, elbow] sim-to-real alignment",
    )

    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds per trial")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true", help="Read sensors & print actions without moving servos")
    parser.add_argument("--show-preview", action="store_true", help="Show OpenCV tracking preview window")
    return parser.parse_args()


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
    )
    # Also tighten real-robot shoulder_lift & elbow_flex limits to match trained +/- pitch_limit_deg around base_pose
    for pj in ("shoulder_lift", "elbow_flex"):
        cal_lo, cal_hi = safety.joint_limits_deg[pj]
        b = base_pose_by_name[pj]
        safety.joint_limits_deg[pj] = (max(cal_lo, b - pitch_limit_deg), min(cal_hi, b + pitch_limit_deg))
    outcomes: Counter[str] = Counter()
    dt = 1.0 / args.hz
    steps_per_trial = int(round(args.duration * args.hz))

    with SO101SafeRobot(port=args.port, robot_id=args.robot_id, safety=safety) as robot, BallTracker(
        camera_index=args.camera, color=args.color, fps=60
    ) as tracker:
        if not args.dry_run:
            print("Moving smoothly to kendama base pose...")
            robot.move_smooth(base_pose_keys, duration_s=1.0)
        robot.record_base_pose()

        expected_drop_m = fk.cup_center_to_anchor_z + args.string_length
        if args.recalibrate_camera or not args.camera_calib.is_file():
            calib = calibrate_camera_plane(tracker, expected_drop_m, args.camera_calib)
        else:
            calib = json.loads(args.camera_calib.read_text(encoding="utf-8"))
            print(f"[Calib] Loaded {args.camera_calib} (scale={calib['meters_per_pixel'] * 1000.0:.3f} mm/px)")

        cup_u0 = float(calib["cup_u0"])
        cup_v0 = float(calib["cup_v0"])
        mpp = float(calib["meters_per_pixel"])
        tracker.meters_per_pixel = mpp

        for trial in range(1, args.trials + 1):
            print(f"\n[Trial {trial}/{args.trials}] Position ball hanging still.")
            input("Press Enter to start 50 Hz RL control (Ctrl+C to abort)...")

            prev_qpos = np.zeros(3, dtype=np.float64)
            qvel = np.zeros(3, dtype=np.float64)
            prev_action = np.zeros(3, dtype=np.float32)
            obs_history: deque[np.ndarray] = deque(maxlen=max(1, history_len))
            last_ball_rel = np.array([0.0, -expected_drop_m], dtype=np.float64)
            t_start = time.perf_counter()

            for step in range(steps_per_trial):
                joints = robot.get_joint_positions()
                cur_deg = np.array([joints[f"{j}.pos"] for j in ACTIVE_KENDAMA_JOINTS], dtype=np.float64)
                qpos = np.deg2rad(cur_deg - base_active_deg) * joint_signs

                if step > 0:
                    raw_qvel = (qpos - prev_qpos) / dt
                    qvel = 0.5 * raw_qvel + 0.5 * qvel
                prev_qpos = qpos

                frame, ball = tracker.read()
                cup_delta = fk.cup_delta_world(qpos)
                cup_h_m = float(cup_delta[horiz_axis])
                cup_z_m = float(cup_delta[2])

                if ball.detected:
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

                if args.show_preview and frame is not None:
                    if ball.detected:
                        cv2.circle(frame, (int(ball.x_px), int(ball.y_px)), int(ball.radius_px), (0, 255, 0), 2)
                    cv2.imshow("SO-101 Real RL Deploy", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                busy_sleep_until(t_start + (step + 1) * dt)

            if not args.dry_run:
                robot.move_smooth(base_pose_keys, duration_s=0.8)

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
