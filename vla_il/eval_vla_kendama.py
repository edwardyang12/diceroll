#!/usr/bin/env python3
"""Real-world 50 Hz evaluation for Track 2 policies (ACT, Diffusion Policy, SmolVLA) on SO-101.

Pipeline per 50 Hz step (zero OpenCV HSV tracker, zero MuJoCo FK, zero camera calibration):
  1. Read 6-DOF SO-101 joint angles (degrees) via `SO101SafeRobot`.
  2. Read upright (`--rotate 180`) front-view RGB camera frame.
  3. Run `policy.select_action` through the saved LeRobot pre/post-processor pipeline.
  4. Send calibrated, velocity-capped 6-DOF joint targets via `SO101SafeRobot`.
  5. Sleep via `busy_sleep_until()` (RAM-buffer frames; write MP4 replay only AFTER trial).

Usage:
  # Dry-run first (live camera + policy inference & latency check without moving motors):
  python vla_il\\eval_vla_kendama.py --checkpoint runs\\vla_act_<ts> --port COM24 --dry-run

  # Live 20-trial Track 2 benchmark:
  python vla_il\\eval_vla_kendama.py --checkpoint runs\\vla_act_<ts> --port COM24 --trials 20
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from common.ball_tracker import VALID_ROTATIONS, BallTracker
from common.robot_interface import (
    DEFAULT_ROBOT_ID,
    SO101SafeRobot,
    SafetyConfig,
    busy_sleep_until,
)
from vla_il.schema import (
    DEFAULT_BASE_POSE_PATH,
    DEFAULT_FPS,
    DEFAULT_TASK_PROMPT,
    array_to_pose_keys,
    load_base_pose_by_name,
    load_vla_policy,
    pose_dict_to_array,
)


def save_trial_video(frames_bgr: list[np.ndarray], duration_s: float, out_path: Path) -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Track 2 VLA / IL policy (ACT, Diffusion Policy, SmolVLA) on real SO-101"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to LeRobot run dir, checkpoint dir, pretrained_model dir, or HF repo ID",
    )
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu, or auto")
    parser.add_argument("--port", type=str, default="COM24")
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID)
    parser.add_argument("--base-pose", type=Path, default=DEFAULT_BASE_POSE_PATH)
    parser.add_argument("--base-pose-key", type=str, default=None)

    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--rotate", type=int, choices=list(VALID_ROTATIONS), default=180)
    parser.add_argument("--mirror-frame", action="store_true")
    parser.add_argument("--flip-vert", action="store_true")

    parser.add_argument("--hz", type=float, default=float(DEFAULT_FPS))
    parser.add_argument("--duration", type=float, default=5.5, help="Seconds per trial")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--max-speed-deg-s", type=float, default=180.0)
    parser.add_argument("--pitch-limit-deg", type=float, default=15.0)
    parser.add_argument(
        "--auto-level-wrist",
        action="store_true",
        help="Override policy's wrist_flex output with SO101SafeRobot auto-leveling (default: False, trust all 6 joints)",
    )
    parser.add_argument("--task", type=str, default=DEFAULT_TASK_PROMPT)

    # Chunking vs. Temporal Ensembling runtime overrides
    parser.add_argument("--temporal-ensemble-coeff", type=float, default=None)
    parser.add_argument("--n-action-steps", type=int, default=None)
    parser.add_argument("--num-inference-steps", type=int, default=None)

    parser.add_argument("--dry-run", action="store_true", help="Run live camera + inference without moving servos")
    parser.add_argument("--show-preview", action="store_true")
    parser.add_argument("--video-dir", type=Path, default=Path("runs/vla_videos"))
    parser.add_argument("--no-record-video", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_pose_by_name = load_base_pose_by_name(args.base_pose, base_pose_key=args.base_pose_key)
    base_pose_keys = {f"{k}.pos": v for k, v in base_pose_by_name.items()}

    loaded = load_vla_policy(
        args.checkpoint,
        device=args.device,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        n_action_steps=args.n_action_steps,
        num_inference_steps=args.num_inference_steps,
        task_prompt=args.task,
    )
    print(
        f"[EvalReal] Loaded policy_type={loaded.policy_type} from {loaded.checkpoint_path} "
        f"on {loaded.device} | expected_hw={loaded.expected_hw} | dry_run={args.dry_run}"
    )

    safety = SafetyConfig.from_calibration(
        robot_id=args.robot_id,
        control_hz=args.hz,
        max_speed_deg_s=args.max_speed_deg_s,
        hw_max_relative_target_deg=25.0,
        auto_level_wrist=args.auto_level_wrist,
    )
    # Enforce task excursion guardrails around kendama_base_pose.json
    pan_lo, pan_hi = safety.joint_limits_deg["shoulder_pan"]
    b_pan = base_pose_by_name["shoulder_pan"]
    safety.joint_limits_deg["shoulder_pan"] = (max(pan_lo, b_pan - 75.0), min(pan_hi, b_pan + 75.0))
    for pj in ("shoulder_lift", "elbow_flex"):
        cal_lo, cal_hi = safety.joint_limits_deg[pj]
        b = base_pose_by_name[pj]
        safety.joint_limits_deg[pj] = (max(cal_lo, b - args.pitch_limit_deg), min(cal_hi, b + args.pitch_limit_deg))

    dt = 1.0 / args.hz
    steps_per_trial = int(round(args.duration * args.hz))
    outcomes: Counter[str] = Counter()
    all_infer_ms: list[float] = []
    session_ts = int(time.time())
    record_video = not args.no_record_video

    with SO101SafeRobot(port=args.port, robot_id=args.robot_id, safety=safety) as robot, BallTracker(
        camera_index=args.camera,
        color="green",
        fps=60,
        rotate=args.rotate,
        flip_h=args.mirror_frame,
        flip_v=args.flip_vert,
    ) as tracker:
        robot.set_base_pose(base_pose_keys)
        if not args.dry_run:
            print("[EvalReal] Moving smoothly to kendama base pose...")
            robot.move_smooth(base_pose_keys, duration_s=1.2)
            robot._last_cmd = dict(base_pose_keys)

        # Warmup one forward pass before timed 50 Hz loop so CUDA/JIT compilation doesn't cause step-0 lag
        warmup_state = pose_dict_to_array(base_pose_keys)
        warm_h, warm_w = loaded.expected_hw or (240, 320)
        loaded.reset()
        _ = loaded.select_action_deg(warmup_state, np.zeros((warm_h, warm_w, 3), dtype=np.uint8), task_prompt=args.task)
        loaded.reset()
        print("[EvalReal] CUDA warmup complete.")

        for trial in range(1, args.trials + 1):
            print(f"\n[Trial {trial}/{args.trials}] Position ball hanging still.")
            input("Press Enter to start 50 Hz VLA/IL control (Ctrl+C to abort)...")

            if not args.dry_run:
                robot._last_cmd = dict(base_pose_keys)
            loaded.reset()
            recorded_frames: list[np.ndarray] = []
            trial_infer_ms: list[float] = []
            t_start = time.perf_counter()

            for step in range(steps_per_trial):
                joints = robot.get_joint_positions()
                state_deg = pose_dict_to_array(joints)

                if tracker._cap is None:
                    break
                ok, raw_bgr = tracker._cap.read()
                if not ok or raw_bgr is None:
                    busy_sleep_until(t_start + (step + 1) * dt)
                    continue
                frame_bgr = tracker.orient_frame(raw_bgr)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                t_inf = time.perf_counter()
                target_deg = loaded.select_action_deg(state_deg, frame_rgb, task_prompt=args.task)
                inf_ms = (time.perf_counter() - t_inf) * 1000.0
                trial_infer_ms.append(inf_ms)
                all_infer_ms.append(inf_ms)

                action_dict = array_to_pose_keys(target_deg)
                if args.dry_run:
                    if step % 10 == 0:
                        delta = target_deg[:4] - state_deg[:4]
                        print(
                            f"  [dry] t={step * dt:4.2f}s inf={inf_ms:5.1f}ms "
                            f"d_pan={delta[0]:+5.1f} d_lift={delta[1]:+5.1f} "
                            f"d_elbow={delta[2]:+5.1f} d_wrist={delta[3]:+5.1f} deg"
                        )
                else:
                    robot.send_action(action_dict, apply_auto_level=args.auto_level_wrist)

                if args.show_preview or record_video:
                    vis = frame_bgr.copy() if record_video else frame_bgr
                    t_now = time.perf_counter() - t_start
                    hud1 = f"{loaded.policy_type.upper()} t={t_now:4.2f}s inf={inf_ms:4.1f}ms"
                    hud2 = f"pan={target_deg[0]:+5.1f} lift={target_deg[1]:+5.1f} elbow={target_deg[2]:+5.1f}"
                    cv2.putText(vis, hud1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3)
                    cv2.putText(vis, hud1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)
                    cv2.putText(vis, hud2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
                    cv2.putText(vis, hud2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                    if record_video:
                        recorded_frames.append(vis)
                    if args.show_preview:
                        cv2.imshow("SO-101 VLA Eval", vis)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                busy_sleep_until(t_start + (step + 1) * dt)

            trial_elapsed = time.perf_counter() - t_start
            if not args.dry_run:
                robot.move_smooth(base_pose_keys, duration_s=1.2)
                robot._last_cmd = dict(base_pose_keys)

            actual_hz = len(trial_infer_ms) / max(1e-3, trial_elapsed)
            mean_ms = float(np.mean(trial_infer_ms)) if trial_infer_ms else 0.0
            p95_ms = float(np.percentile(trial_infer_ms, 95)) if trial_infer_ms else 0.0
            print(
                f"[Trial {trial}] loop={actual_hz:.1f} Hz | infer mean={mean_ms:.1f} ms, p95={p95_ms:.1f} ms"
            )

            if record_video and recorded_frames:
                tag = "dry" if args.dry_run else f"trial_{trial:02d}"
                video_out = args.video_dir / f"vla_{loaded.policy_type}_{session_ts}_{tag}.mp4"
                save_trial_video(recorded_frames, trial_elapsed, video_out)

            if args.dry_run:
                break

            res = input("Outcome? [c=catch, s=short_of_rim, r=rim_bounce, m=mistimed, q=quit]: ").strip().lower()
            if res == "q":
                break
            label = {
                "c": "catch",
                "s": "short_of_rim",
                "r": "rim_bounce",
                "m": "mistimed_intercept",
            }.get(res, res)
            outcomes[label] += 1

    if args.show_preview:
        cv2.destroyAllWindows()

    total = sum(outcomes.values())
    if total > 0:
        catches = outcomes["catch"]
        print(f"\n=== TRACK 2 ({loaded.policy_type.upper()}) REAL-WORLD EVALUATION SUMMARY ===")
        print(f"Catch Success Rate: {catches}/{total} ({100.0 * catches / total:.1f}%)")
        if all_infer_ms:
            print(
                f"Inference Latency : mean={np.mean(all_infer_ms):.2f} ms | "
                f"p95={np.percentile(all_infer_ms, 95):.2f} ms"
            )
        print("Failure Breakdown :", dict(outcomes))


if __name__ == "__main__":
    main()
