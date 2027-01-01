#!/usr/bin/env python3
"""Closed-loop MuJoCo evaluation for Track 2 policies (ACT, Diffusion Policy, SmolVLA).

Evaluates any trained LeRobot checkpoint inside `SO101KendamaEnv` at 50 Hz:
  - Renders `front_cam` RGB frames (with optional visual DR to test generalization).
  - Feeds `(observation.state [6-DOF real deg], observation.images.front, task)` to the policy.
  - Converts predicted 6-DOF target degrees back to MuJoCo's 3D velocity-capped delta action.
  - Reports Catch Success Rate, Failure Mode Breakdown, and inference latency (mean & p95 ms).
  - Supports runtime `--temporal-ensemble-coeff` and `--n-action-steps` overrides to directly
    benchmark action chunking vs. temporal ensembling on the same checkpoint.

Usage:
  python vla_il\\eval_sim.py --checkpoint runs\\vla_act_<ts> --episodes 20
  python vla_il\\eval_sim.py --checkpoint runs\\vla_act_<ts> --temporal-ensemble-coeff 0.01 --video runs\\vla_sim_eval.mp4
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
import mujoco
import numpy as np

from common.robot_interface import DEFAULT_ROBOT_ID
from sim_rl.env_kendama import DEFAULT_XML_PATH, SO101KendamaEnv
from vla_il.schema import (
    DEFAULT_BASE_POSE_PATH,
    DEFAULT_FPS,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_TASK_PROMPT,
    VALID_VISUAL_DR_MODES,
    VisualDomainRandomizer,
    load_base_pose_by_name,
    load_vla_policy,
    parse_joint_signs,
    real_deg_to_sim_action,
    sim_joints_to_real_deg,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Track 2 VLA / IL policy (ACT, Diffusion, SmolVLA) closed-loop in MuJoCo"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to LeRobot run dir, checkpoint dir, pretrained_model dir, or HF repo ID",
    )
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu, or auto")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH)
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID)
    parser.add_argument("--base-pose", type=Path, default=DEFAULT_BASE_POSE_PATH)
    parser.add_argument("--base-pose-key", type=str, default=None)
    parser.add_argument("--joint-signs", type=str, default="-1,1,1")
    parser.add_argument("--max-speed-deg-s", type=float, default=180.0)
    parser.add_argument("--pitch-limit-deg", type=float, default=15.0)

    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-seconds", type=float, default=5.0)
    parser.add_argument("--no-domain-rand", action="store_true", help="Disable physics DR during eval")
    parser.add_argument(
        "--visual-dr",
        choices=list(VALID_VISUAL_DR_MODES),
        default="real_matched",
        help="Visual DR mode for eval rendering",
    )
    parser.add_argument("--camera", choices=["front_cam", "side_cam", "iso_cam"], default="front_cam")
    parser.add_argument("--width", type=int, default=None, help="Override render width (defaults to policy shape)")
    parser.add_argument("--height", type=int, default=None, help="Override render height (defaults to policy shape)")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK_PROMPT)

    # Chunking vs. Temporal Ensembling ablation knobs
    parser.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="ACT only: override temporal_ensemble_coeff (e.g. 0.01; automatically sets n_action_steps=1)",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Override action chunk execution steps (e.g. 1, 10, 25, 50)",
    )
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="Diffusion only: override DDIM/DDPM denoising steps",
    )

    parser.add_argument("--render", action="store_true", help="Show interactive MuJoCo viewer")
    parser.add_argument("--video", type=Path, default=None, help="Optional output MP4 path")
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    joint_signs = parse_joint_signs(args.joint_signs)
    base_pose_by_name = load_base_pose_by_name(args.base_pose, base_pose_key=args.base_pose_key)

    loaded = load_vla_policy(
        args.checkpoint,
        device=args.device,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        n_action_steps=args.n_action_steps,
        num_inference_steps=args.num_inference_steps,
        task_prompt=args.task,
    )

    if args.height is not None and args.width is not None:
        render_h, render_w = args.height, args.width
    elif loaded.expected_hw is not None:
        render_h, render_w = loaded.expected_hw
    else:
        render_h, render_w = DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH

    print(
        f"[EvalSim] Loaded policy_type={loaded.policy_type} from {loaded.checkpoint_path} "
        f"on {loaded.device} | image_keys={loaded.image_keys} | render={render_w}x{render_h}"
    )
    if hasattr(loaded.config, "n_action_steps"):
        te = getattr(loaded.config, "temporal_ensemble_coeff", None)
        cs = getattr(loaded.config, "chunk_size", getattr(loaded.config, "horizon", None))
        print(f"[EvalSim] chunk_size/horizon={cs} | n_action_steps={loaded.config.n_action_steps} | temporal_ensemble={te}")

    env = SO101KendamaEnv(
        xml_path=args.xml,
        control_hz=DEFAULT_FPS,
        max_episode_seconds=args.episode_seconds,
        domain_rand=not args.no_domain_rand,
        obs_mode="front_2d",
        history_len=1,
        max_speed_deg_s=args.max_speed_deg_s,
        pitch_limit_deg=args.pitch_limit_deg,
        render_mode="human" if args.render else None,
        camera_name=args.camera,
        robot_id=args.robot_id,
        base_pose_path=args.base_pose,
        base_pose_key=args.base_pose_key,
    )
    renderer = mujoco.Renderer(env.model, height=render_h, width=render_w)
    vdr = VisualDomainRandomizer(env.model, camera_name=args.camera)

    writer = None
    if args.video is not None:
        args.video.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    outcomes: Counter[str] = Counter()
    max_heights: list[float] = []
    infer_ms: list[float] = []

    try:
        for ep in range(args.episodes):
            env.reset(seed=int(args.seed + ep))
            vdr.randomize_episode(args.visual_dr, rng)
            loaded.reset()
            ep_info: dict = {}

            while True:
                state_deg = sim_joints_to_real_deg(
                    env.data.qpos[env._qpos_idx],
                    float(env.data.qpos[env._wrist_qpos_adr]),
                    base_pose_by_name,
                    joint_signs=joint_signs,
                )
                renderer.update_scene(env.data, camera=args.camera)
                frame_rgb = vdr.augment_rgb_frame(renderer.render(), args.visual_dr, rng)

                t0 = time.perf_counter()
                target_deg = loaded.select_action_deg(state_deg, frame_rgb, task_prompt=args.task)
                infer_ms.append((time.perf_counter() - t0) * 1000.0)

                action_rl = real_deg_to_sim_action(
                    target_deg,
                    env._cmd_targets,
                    env.max_step_rad,
                    base_pose_by_name,
                    joint_signs=joint_signs,
                )
                _obs, _reward, terminated, truncated, ep_info = env.step(action_rl)

                if args.video is not None:
                    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    if writer is None:
                        h, w = bgr.shape[:2]
                        writer = cv2.VideoWriter(
                            str(args.video),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            float(DEFAULT_FPS),
                            (w, h),
                        )
                    t_s = env.steps * env.control_dt
                    rim_cm = float(ep_info.get("ball_rel_rim_z", 0.0)) * 100.0
                    status = "CAUGHT!" if ep_info.get("caught") else ("IN CUP" if ep_info.get("in_cup") else "SWING")
                    hud = f"{loaded.policy_type} ep={ep + 1}/{args.episodes} t={t_s:.2f}s z={rim_cm:+5.1f}cm {status}"
                    cv2.putText(bgr, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                    cv2.putText(bgr, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                    writer.write(bgr)
                elif args.render:
                    time.sleep(env.control_dt)

                if terminated or truncated:
                    break

            outcome = str(ep_info.get("outcome", "catch" if ep_info.get("caught") else "unknown"))
            outcomes[outcome] += 1
            max_heights.append(float(ep_info.get("max_ball_rel_rim_z", -1.0)))
            print(
                f"  Episode {ep + 1:2d}/{args.episodes}: outcome={outcome:<18s} "
                f"max_rim_z={max_heights[-1] * 100:+5.1f} cm  steps={env.steps}"
            )
    finally:
        if writer is not None:
            writer.release()
            print(f"[Video] Saved sim eval replay to {args.video.resolve()}")
        renderer.close()
        env.close()

    catches = outcomes["catch"]
    p50 = float(np.percentile(infer_ms, 50)) if infer_ms else 0.0
    p95 = float(np.percentile(infer_ms, 95)) if infer_ms else 0.0
    mean_ms = float(np.mean(infer_ms)) if infer_ms else 0.0
    print(f"\n=== TRACK 2 ({loaded.policy_type.upper()}) SIM EVALUATION SUMMARY ===")
    print(f"Catch Success Rate : {catches}/{args.episodes} ({100.0 * catches / max(1, args.episodes):.1f}%)")
    print(f"Mean Max Rim Height: {np.mean(max_heights) * 100:+.1f} cm")
    print(f"Inference Latency  : mean={mean_ms:.2f} ms | p50={p50:.2f} ms | p95={p95:.2f} ms (50 Hz budget = 20.0 ms)")
    print("Failure Breakdown  :", dict(outcomes))


if __name__ == "__main__":
    main()
