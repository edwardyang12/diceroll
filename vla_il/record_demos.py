#!/usr/bin/env python3
"""Record 50 Hz real-world SO-101 Kendama demonstrations into a LeRobot v3 dataset.

Supports zero-teleop automated teacher distillation so human teleop is NOT required:
  - `--source ppo`       : Distill catches from a Track 1 PPO policy running on the real SO-101.
  - `--source primitive` : Distill catches from Track 3's parameterized resonant-pump primitive
                           (with optional parameter jitter for demonstration diversity).
  - `--source teleop`    : Passive 50 Hz state+RGB recording (optional fallback).

Timing contract (Windows 50 Hz):
  - Zero disk I/O and zero video encoding inside the 50 Hz loop.
  - Raw clean upright RGB frames (`--rotate 180`), 6-DOF states, and 6-DOF target actions
    are buffered in RAM during each 5-6 s trial and only flushed to LeRobotDataset AFTER
    the arm returns smoothly to `kendama_base_pose.json` and the operator confirms a catch.

Schema matches `vla_il/collect_sim_demos.py` identically for sim-only, real-only, or
sim+real co-training across ACT, Diffusion Policy, and SmolVLA.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import deque
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from common.ball_tracker import HSV_PRESETS, VALID_ROTATIONS, BallTracker
from common.robot_interface import (
    ACTIVE_KENDAMA_JOINTS,
    DEFAULT_ROBOT_ID,
    SO101SafeRobot,
    SafetyConfig,
    busy_sleep_until,
)
from llm_robotics.primitives import KendamaParams
from vla_il.schema import (
    ACTION_KEY,
    DEFAULT_BASE_POSE_PATH,
    DEFAULT_FPS,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_TASK_PROMPT,
    IMAGE_KEY,
    STATE_KEY,
    load_base_pose_by_name,
    parse_joint_signs,
    pose_dict_to_array,
    resize_rgb_if_needed,
    build_dataset_features,
)


def _save_replay_mp4(frames_bgr: list[np.ndarray], duration_s: float, out_path: Path) -> None:
    if not frames_bgr:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    fps = float(np.clip(len(frames_bgr) / max(0.1, duration_s), 5.0, 60.0))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for f in frames_bgr:
            writer.write(f)
    finally:
        writer.release()
    print(f"[Video] Saved replay to {out_path} ({len(frames_bgr)} frames @ {fps:.1f} FPS)")


def _run_ppo_trial(
    robot: SO101SafeRobot,
    tracker: BallTracker,
    ppo_ctx: dict,
    base_pose_keys: dict[str, float],
    base_active_deg: np.ndarray,
    joint_signs: np.ndarray,
    hz: float,
    duration_s: float,
    target_hw: tuple[int, int],
    show_preview: bool,
    record_replay: bool,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[np.ndarray], float]:
    """Execute one 50 Hz real-robot PPO teacher rollout while buffering clean RGB + state + action."""
    dt = 1.0 / hz
    steps = int(round(duration_s * hz))
    model = ppo_ctx["model"]
    normalizer = ppo_ctx["normalizer"]
    fk = ppo_ctx["fk"]
    horiz_axis = ppo_ctx["horiz_axis"]
    horiz_sign = ppo_ctx["horiz_sign"]
    history_len = ppo_ctx["history_len"]
    cup_u0 = ppo_ctx["cup_u0"]
    cup_v0 = ppo_ctx["cup_v0"]
    ball_u0 = ppo_ctx.get("ball_u0", cup_u0)
    ball_v0 = ppo_ctx.get("ball_v0", cup_v0 + ppo_ctx["expected_drop_m"] / max(1e-6, ppo_ctx["mpp"]))
    mpp = ppo_ctx["mpp"]
    fk_horiz_scale = ppo_ctx["fk_horiz_scale"]
    expected_drop_m = ppo_ctx["expected_drop_m"]
    max_tether_px = (expected_drop_m + 0.12) / max(1e-6, mpp)

    robot._last_cmd = dict(base_pose_keys)
    tracker.reset_track(prior_px=(ball_u0, ball_v0))
    prev_qpos = np.zeros(3, dtype=np.float64)
    qvel = np.zeros(3, dtype=np.float64)
    prev_action = np.zeros(3, dtype=np.float32)
    obs_history: deque[np.ndarray] = deque(maxlen=max(1, history_len))
    last_ball_rel = np.array([0.0, -expected_drop_m], dtype=np.float64)

    ep_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    replay_frames: list[np.ndarray] = []
    t_start = time.perf_counter()
    prev_step_t = t_start

    for step in range(steps):
        step_now = time.perf_counter()
        joints = robot.get_joint_positions()
        state_deg = pose_dict_to_array(joints)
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
        cup_z_m = float(cup_delta[2])
        fk_u = cup_u0 + horiz_sign * cup_h_m / mpp
        fk_v = cup_v0 - cup_z_m / mpp

        frame_bgr, ball = tracker.read(cup_px=(fk_u, fk_v), max_tether_px=max_tether_px)
        if frame_bgr is None:
            busy_sleep_until(t_start + (step + 1) * dt)
            continue

        # Save CLEAN raw RGB frame (resized) before drawing any preview overlays
        clean_rgb = resize_rgb_if_needed(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), target_hw)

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
                [qpos[0], qpos[1], qpos[2], prev_action[0], prev_action[1], prev_action[2], ball_rel_h, ball_rel_z],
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
                [qpos[0], qpos[1], qpos[2], qvel[0], qvel[1], qvel[2], ball_rel_h, ball_rel_z, ball_vh_m, ball_vz_m],
                dtype=np.float32,
            )

        norm_obs = normalizer.normalize(obs)
        action_rl, _ = model.predict(norm_obs, deterministic=True)
        prev_action = np.clip(np.asarray(action_rl, dtype=np.float32), -1.0, 1.0)
        robot_action = prev_action.astype(np.float64) * joint_signs

        safe_cmd = robot.send_normalized_delta(robot_action.tolist())
        action_deg = pose_dict_to_array(safe_cmd)
        ep_buffer.append((state_deg, action_deg, clean_rgb))

        if show_preview or record_replay:
            vis = frame_bgr.copy()
            if ball.detected:
                cv2.circle(vis, (int(ball.x_px), int(ball.y_px)), int(ball.radius_px), (0, 255, 0), 2)
            t_now = time.perf_counter() - t_start
            cv2.putText(vis, f"REC[ppo] t={t_now:4.2f}s", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if record_replay:
                replay_frames.append(vis)
            if show_preview:
                cv2.imshow("SO-101 Demo Recorder", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        busy_sleep_until(t_start + (step + 1) * dt)

    return ep_buffer, replay_frames, time.perf_counter() - t_start


def _run_primitive_trial(
    robot: SO101SafeRobot,
    cap_orient_fn,
    params: KendamaParams,
    base_pose_keys: dict[str, float],
    hz: float,
    post_catch_hold_s: float,
    target_hw: tuple[int, int],
    show_preview: bool,
    record_replay: bool,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[np.ndarray], float]:
    """Execute Track 3's resonant pump + apex catch anchored to fixed base_pose while recording 50 Hz."""
    dt = 1.0 / hz
    robot._last_cmd = dict(base_pose_keys)
    pump_steps = max(1, int(round((params.cycles / params.freq_hz) * hz)))
    catch_steps = max(1, int(round(params.catch_duration_s * hz)))
    hold_steps = max(1, int(round(post_catch_hold_s * hz)))

    ep_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    replay_frames: list[np.ndarray] = []
    t_start = time.perf_counter()
    step_idx = 0
    last_pan_offset = 0.0

    def _capture_and_send(target_cmd: dict[str, float], phase_label: str) -> bool:
        nonlocal step_idx
        joints = robot.get_joint_positions()
        state_deg = pose_dict_to_array(joints)
        frame_bgr = cap_orient_fn()
        safe_cmd = robot.send_action(target_cmd, apply_auto_level=True)
        action_deg = pose_dict_to_array(safe_cmd)

        if frame_bgr is not None:
            clean_rgb = resize_rgb_if_needed(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), target_hw)
            ep_buffer.append((state_deg, action_deg, clean_rgb))
            if show_preview or record_replay:
                vis = frame_bgr.copy()
                t_now = time.perf_counter() - t_start
                cv2.putText(
                    vis,
                    f"REC[prim:{phase_label}] t={t_now:4.2f}s",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )
                if record_replay:
                    replay_frames.append(vis)
                if show_preview:
                    cv2.imshow("SO-101 Demo Recorder", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        return False

        step_idx += 1
        busy_sleep_until(t_start + step_idx * dt)
        return True

    # Phase 1: Resonant side-to-side shoulder_pan pumping with 0.5-cycle ramp-in
    for s in range(pump_steps):
        t = s * dt
        ramp = min(1.0, t * params.freq_hz * 2.0)
        last_pan_offset = ramp * params.amp_deg * math.sin(2.0 * math.pi * params.freq_hz * t)
        cmd = dict(base_pose_keys)
        cmd["shoulder_pan.pos"] = base_pose_keys["shoulder_pan.pos"] + last_pan_offset
        if not _capture_and_send(cmd, "pump"):
            return ep_buffer, replay_frames, time.perf_counter() - t_start

    # Phase 2: Apex pan intercept + soft downward drop to damp bounce
    start_pan = base_pose_keys["shoulder_pan.pos"] + last_pan_offset
    target_pan = start_pan + params.catch_pan_offset
    target_lift = base_pose_keys["shoulder_lift.pos"] + params.catch_drop_deg
    target_elbow = base_pose_keys["elbow_flex.pos"] - params.catch_drop_deg
    final_cmd = dict(base_pose_keys)

    for i in range(1, catch_steps + 1):
        alpha = i / catch_steps
        cmd = dict(base_pose_keys)
        cmd["shoulder_pan.pos"] = start_pan + alpha * (target_pan - start_pan)
        cmd["shoulder_lift.pos"] = base_pose_keys["shoulder_lift.pos"] + alpha * (
            target_lift - base_pose_keys["shoulder_lift.pos"]
        )
        cmd["elbow_flex.pos"] = base_pose_keys["elbow_flex.pos"] + alpha * (
            target_elbow - base_pose_keys["elbow_flex.pos"]
        )
        final_cmd = cmd
        if not _capture_and_send(cmd, "catch"):
            return ep_buffer, replay_frames, time.perf_counter() - t_start

    # Phase 3: Hold still after catch so the policy learns to stabilize the caught ball
    for _ in range(hold_steps):
        if not _capture_and_send(final_cmd, "hold"):
            break

    return ep_buffer, replay_frames, time.perf_counter() - t_start


def _run_teleop_trial(
    robot: SO101SafeRobot,
    cap_orient_fn,
    hz: float,
    duration_s: float,
    target_hw: tuple[int, int],
    show_preview: bool,
    record_replay: bool,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[np.ndarray], float]:
    """Passive 50 Hz recorder for optional teleop / manual demonstrations."""
    dt = 1.0 / hz
    steps = int(round(duration_s * hz))
    raw_samples: list[tuple[np.ndarray, np.ndarray]] = []
    replay_frames: list[np.ndarray] = []
    t_start = time.perf_counter()

    for step in range(steps):
        state_deg = pose_dict_to_array(robot.get_joint_positions())
        frame_bgr = cap_orient_fn()
        if frame_bgr is not None:
            clean_rgb = resize_rgb_if_needed(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), target_hw)
            raw_samples.append((state_deg, clean_rgb))
            if show_preview or record_replay:
                vis = frame_bgr.copy()
                t_now = time.perf_counter() - t_start
                cv2.putText(vis, f"REC[teleop] t={t_now:4.2f}s", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                if record_replay:
                    replay_frames.append(vis)
                if show_preview:
                    cv2.imshow("SO-101 Demo Recorder", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        busy_sleep_until(t_start + (step + 1) * dt)

    ep_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i, (state_deg, clean_rgb) in enumerate(raw_samples):
        next_state = raw_samples[min(i + 1, len(raw_samples) - 1)][0]
        ep_buffer.append((state_deg, next_state.copy(), clean_rgb))
    return ep_buffer, replay_frames, time.perf_counter() - t_start


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record 50 Hz real-robot SO-101 Kendama demos into a LeRobot v3 dataset (no teleop required)"
    )
    parser.add_argument(
        "--source",
        choices=["ppo", "primitive", "teleop"],
        default="ppo",
        help="Demo teacher source: Track 1 PPO policy, Track 3 resonant primitive, or passive teleop",
    )
    parser.add_argument("--port", type=str, default="COM24")
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID)
    parser.add_argument("--base-pose", type=Path, default=DEFAULT_BASE_POSE_PATH)
    parser.add_argument("--base-pose-key", type=str, default=None)

    # Dataset output options
    parser.add_argument("--out", type=Path, default=Path("data/kendama_real_demos"))
    parser.add_argument("--repo-id", type=str, default="local/so101_kendama_real")
    parser.add_argument("--resume", action="store_true", help="Resume appending episodes to an existing dataset at --out")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing directory at --out")
    parser.add_argument("--episodes", type=int, default=40, help="Target number of saved catch episodes")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK_PROMPT)
    parser.add_argument("--no-video", action="store_true", help="Store raw images instead of MP4 videos")

    # Camera options (validated defaults from design doc: front camera upside down -> --rotate 180)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--color", choices=list(HSV_PRESETS), default="green")
    parser.add_argument("--rotate", type=int, choices=list(VALID_ROTATIONS), default=180)
    parser.add_argument("--mirror-frame", action="store_true")
    parser.add_argument("--flip-vert", action="store_true")
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_HEIGHT)
    parser.add_argument("--hz", type=float, default=float(DEFAULT_FPS))
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds per trial (for ppo/teleop)")
    parser.add_argument("--show-preview", action="store_true")
    parser.add_argument("--replay-dir", type=Path, default=Path("runs/vla_record_videos"))
    parser.add_argument("--no-replay-video", action="store_true")
    parser.add_argument("--auto-save", action="store_true", help="Save every trial automatically without prompt")

    # PPO teacher options (`--source ppo`)
    parser.add_argument("--model", type=Path, default=Path("runs/ppo_kendama_1798764549/best/best_model.zip"))
    parser.add_argument("--vecnorm", type=Path, default=None)
    parser.add_argument("--camera-calib", type=Path, default=Path("camera_calib.json"))
    parser.add_argument("--string-length", type=float, default=0.25)
    parser.add_argument("--flip-horiz", action="store_true")
    parser.add_argument("--joint-signs", type=str, default="-1,1,1")
    parser.add_argument("--max-speed-deg-s", type=float, default=180.0)
    parser.add_argument("--pitch-limit-deg", type=float, default=15.0)

    # Primitive teacher options (`--source primitive`)
    parser.add_argument("--freq", type=float, default=0.90)
    parser.add_argument("--amp", type=float, default=25.0)
    parser.add_argument("--cycles", type=float, default=3.5)
    parser.add_argument("--catch-pan-offset", type=float, default=10.0)
    parser.add_argument("--catch-drop-deg", type=float, default=8.0)
    parser.add_argument("--catch-duration", type=float, default=0.30)
    parser.add_argument("--post-catch-hold", type=float, default=0.80, help="Seconds to hold still after primitive catch")
    parser.add_argument("--jitter", action="store_true", help="Add small random jitter to primitive params for diversity")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from lerobot.datasets import LeRobotDataset

    base_pose_by_name = load_base_pose_by_name(args.base_pose, base_pose_key=args.base_pose_key)
    base_pose_keys = {f"{k}.pos": v for k, v in base_pose_by_name.items()}
    base_active_deg = np.array([base_pose_by_name[j] for j in ACTIVE_KENDAMA_JOINTS], dtype=np.float64)
    joint_signs = parse_joint_signs(args.joint_signs)
    target_hw = (args.height, args.width)

    max_speed_deg_s = args.max_speed_deg_s
    pitch_limit_deg = args.pitch_limit_deg
    ppo_ctx: dict | None = None

    if args.source == "ppo":
        from stable_baselines3 import PPO
        from sim_rl.deploy_real import MuJoCoCupFK, ObsNormalizer
        from sim_rl.env_kendama import DEFAULT_XML_PATH
        from sim_rl.eval_sim import infer_obs_config

        if not args.model.is_file():
            raise FileNotFoundError(f"PPO teacher model not found: {args.model}")
        obs_mode, history_len, inferred_speed, inferred_pitch = infer_obs_config(
            args.model, None, None, None, None
        )
        max_speed_deg_s = inferred_speed
        pitch_limit_deg = inferred_pitch
        if obs_mode not in ("front_2d", "side_2d"):
            raise ValueError(f"--source ppo requires a single-camera policy, got obs_mode={obs_mode!r}")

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

        if not args.camera_calib.is_file():
            raise FileNotFoundError(
                f"Camera calibration '{args.camera_calib}' not found. Run sim_rl/deploy_real.py once to calibrate."
            )
        calib = json.loads(args.camera_calib.read_text(encoding="utf-8"))
        fk = MuJoCoCupFK(DEFAULT_XML_PATH)
        expected_drop_m = fk.cup_center_to_anchor_z + args.string_length
        mpp_val = float(calib["meters_per_pixel"])
        ppo_ctx = {
            "model": PPO.load(str(args.model), device="cpu"),
            "normalizer": ObsNormalizer(vecnorm_path),
            "fk": fk,
            "horiz_axis": 1 if obs_mode == "front_2d" else 0,
            "horiz_sign": -1.0 if args.flip_horiz else 1.0,
            "history_len": history_len,
            "cup_u0": float(calib["cup_u0"]),
            "cup_v0": float(calib["cup_v0"]),
            "ball_u0": float(calib.get("ball_u0", calib["cup_u0"])),
            "ball_v0": float(calib.get("ball_v0", float(calib["cup_v0"]) + expected_drop_m / max(1e-6, mpp_val))),
            "mpp": mpp_val,
            "fk_horiz_scale": float(calib.get("fk_horiz_scale", 1.0)),
            "expected_drop_m": expected_drop_m,
            "exclude_rects": [
                (int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in calib.get("exclude_rects", []) if len(r) == 4
            ],
        }
        print(
            f"[Record] Source=PPO ({args.model}) | obs_mode={obs_mode}, hist={history_len}, "
            f"speed={max_speed_deg_s:.0f} deg/s, pitch=+/-{pitch_limit_deg:.0f} deg"
        )
    else:
        print(f"[Record] Source={args.source} | speed={max_speed_deg_s:.0f} deg/s")

    if args.out.exists():
        if args.resume:
            pass
        elif args.overwrite:
            shutil.rmtree(args.out)
        else:
            raise FileExistsError(
                f"Dataset directory '{args.out}' already exists. Pass --resume or --overwrite."
            )

    features = build_dataset_features(
        height=args.height,
        width=args.width,
        use_videos=not args.no_video,
    )
    if args.resume and args.out.exists():
        dataset = LeRobotDataset.resume(repo_id=args.repo_id, root=args.out, batch_encoding_size=1)
        print(f"[Record] Resuming dataset at {args.out} (existing episodes={dataset.num_episodes})")
    else:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=int(round(args.hz)),
            features=features,
            root=args.out,
            robot_type="so101_follower",
            use_videos=not args.no_video,
            batch_encoding_size=1,
        )

    safety = SafetyConfig.from_calibration(
        robot_id=args.robot_id,
        control_hz=args.hz,
        max_speed_deg_s=max_speed_deg_s,
        hw_max_relative_target_deg=25.0,
    )
    # Enforce task excursion envelope around kendama_base_pose.json
    pan_lo, pan_hi = safety.joint_limits_deg["shoulder_pan"]
    b_pan = base_pose_by_name["shoulder_pan"]
    safety.joint_limits_deg["shoulder_pan"] = (max(pan_lo, b_pan - 75.0), min(pan_hi, b_pan + 75.0))
    for pj in ("shoulder_lift", "elbow_flex"):
        cal_lo, cal_hi = safety.joint_limits_deg[pj]
        b = base_pose_by_name[pj]
        safety.joint_limits_deg[pj] = (max(cal_lo, b - pitch_limit_deg), min(cal_hi, b + pitch_limit_deg))

    rng = np.random.default_rng()
    saved_count = 0
    trial_num = 0
    session_ts = int(time.time())
    record_replay = not args.no_replay_video

    try:
        with SO101SafeRobot(port=args.port, robot_id=args.robot_id, safety=safety) as robot, BallTracker(
            camera_index=args.camera,
            color=args.color,
            fps=60,
            rotate=args.rotate,
            flip_h=args.mirror_frame,
            flip_v=args.flip_vert,
        ) as tracker:
            robot.set_base_pose(base_pose_keys)
            if args.source != "teleop":
                print("[Record] Moving smoothly to kendama base pose...")
                robot.move_smooth(base_pose_keys, duration_s=1.2)
                robot._last_cmd = dict(base_pose_keys)

            if ppo_ctx is not None:
                tracker.meters_per_pixel = ppo_ctx["mpp"]
                if ppo_ctx.get("exclude_rects"):
                    tracker.set_exclude_rects(ppo_ctx["exclude_rects"])
                print("[Record] Learning background distractors (1.5s)...")
                tracker.capture_background(
                    duration_s=1.5,
                    protect_circle=(ppo_ctx["ball_u0"], ppo_ctx["ball_v0"], 44.0),
                )

            def _read_oriented_bgr() -> np.ndarray | None:
                frame, _ts, _seq = tracker.read_frame()
                return frame

            while saved_count < args.episodes:
                trial_num += 1
                print(
                    f"\n[Saved {saved_count}/{args.episodes} | Trial {trial_num}] "
                    "Settle ball hanging still, then press Enter to run teacher (or 'q'+Enter to finish)..."
                )
                go = input("> ").strip().lower()
                if go == "q":
                    break

                if args.source == "ppo":
                    assert ppo_ctx is not None
                    ep_buffer, replay_frames, elapsed = _run_ppo_trial(
                        robot=robot,
                        tracker=tracker,
                        ppo_ctx=ppo_ctx,
                        base_pose_keys=base_pose_keys,
                        base_active_deg=base_active_deg,
                        joint_signs=joint_signs,
                        hz=args.hz,
                        duration_s=args.duration,
                        target_hw=target_hw,
                        show_preview=args.show_preview,
                        record_replay=record_replay,
                    )
                elif args.source == "primitive":
                    params = KendamaParams(
                        freq_hz=args.freq + (float(rng.uniform(-0.02, 0.02)) if args.jitter else 0.0),
                        amp_deg=args.amp + (float(rng.uniform(-2.0, 2.0)) if args.jitter else 0.0),
                        cycles=args.cycles,
                        catch_pan_offset=args.catch_pan_offset + (float(rng.uniform(-2.0, 2.0)) if args.jitter else 0.0),
                        catch_drop_deg=args.catch_drop_deg + (float(rng.uniform(-1.5, 1.5)) if args.jitter else 0.0),
                        catch_duration_s=args.catch_duration,
                    )
                    ep_buffer, replay_frames, elapsed = _run_primitive_trial(
                        robot=robot,
                        cap_orient_fn=_read_oriented_bgr,
                        params=params,
                        base_pose_keys=base_pose_keys,
                        hz=args.hz,
                        post_catch_hold_s=args.post_catch_hold,
                        target_hw=target_hw,
                        show_preview=args.show_preview,
                        record_replay=record_replay,
                    )
                else:
                    ep_buffer, replay_frames, elapsed = _run_teleop_trial(
                        robot=robot,
                        cap_orient_fn=_read_oriented_bgr,
                        hz=args.hz,
                        duration_s=args.duration,
                        target_hw=target_hw,
                        show_preview=args.show_preview,
                        record_replay=record_replay,
                    )

                if args.source != "teleop":
                    robot.move_smooth(base_pose_keys, duration_s=1.2)
                    robot._last_cmd = dict(base_pose_keys)

                actual_hz = len(ep_buffer) / max(1e-3, elapsed)
                print(f"[Record] Captured {len(ep_buffer)} frames in {elapsed:.2f}s ({actual_hz:.1f} Hz).")

                if record_replay and replay_frames:
                    _save_replay_mp4(
                        replay_frames,
                        elapsed,
                        args.replay_dir / f"rec_{session_ts}_trial_{trial_num:02d}.mp4",
                    )

                if not ep_buffer:
                    print("[Record] Empty episode buffer; discarding.")
                    continue

                if args.auto_save:
                    choice = "s"
                else:
                    choice = input("Keep this episode in dataset? [s=save catch, d=discard, q=quit]: ").strip().lower()

                if choice == "s":
                    for state_deg, action_deg, clean_rgb in ep_buffer:
                        dataset.add_frame(
                            {
                                STATE_KEY: state_deg,
                                ACTION_KEY: action_deg,
                                IMAGE_KEY: clean_rgb,
                                "task": args.task,
                            }
                        )
                    dataset.save_episode()
                    saved_count += 1
                    print(f"[Record] Saved episode #{dataset.num_episodes} ({saved_count}/{args.episodes} this session).")
                elif choice == "q":
                    break
                else:
                    print("[Record] Discarded trial.")
    finally:
        if args.show_preview:
            cv2.destroyAllWindows()
        if dataset.num_episodes > 0:
            dataset.finalize()
            print(
                f"[Record] Finalized LeRobot dataset at {args.out.resolve()} "
                f"(total episodes={dataset.num_episodes}, total frames={dataset.num_frames})"
            )


if __name__ == "__main__":
    main()
