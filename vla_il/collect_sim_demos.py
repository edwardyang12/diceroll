#!/usr/bin/env python3
"""Distill successful Track 1 MuJoCo PPO rollouts into a LeRobot v3 dataset for Track 2 (VLA / IL).

Why this exists:
  - Human teleop for cup-and-ball (kendama) is prohibitively hard without haptics.
  - Track 1 PPO (`runs/ppo_kendama_1798764549`) already catches consistently in MuJoCo.
  - This script rolls out the PPO teacher in `SO101KendamaEnv`, filters for clean catches,
    renders `front_cam` with optional visual domain randomization (`none`, `real_matched`, `full`),
    maps joint trajectories into exact real SO-101 degrees around `kendama_base_pose.json`,
    and saves a standard LeRobot v3 dataset ready for ACT, Diffusion Policy, and SmolVLA.

Usage:
  python vla_il\\collect_sim_demos.py ^
      --model runs\\ppo_kendama_1798764549\\best\\best_model.zip ^
      --out data\\kendama_sim_demos --episodes 60 --visual-dr real_matched
"""

from __future__ import annotations

import argparse
import json
import shutil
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
from sim_rl.deploy_real import ObsNormalizer
from sim_rl.env_kendama import DEFAULT_XML_PATH, SO101KendamaEnv
from sim_rl.eval_sim import infer_obs_config
from vla_il.schema import (
    ACTION_KEY,
    DEFAULT_BASE_POSE_PATH,
    DEFAULT_FPS,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_TASK_PROMPT,
    IMAGE_KEY,
    STATE_KEY,
    VALID_VISUAL_DR_MODES,
    VisualDomainRandomizer,
    build_dataset_features,
    load_base_pose_by_name,
    parse_joint_signs,
    sim_joints_to_real_deg,
)


def find_vecnorm_path(model_path: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    for cand in (
        model_path.parent / "best_vec_normalize.pkl",
        model_path.parent.parent / "best_vec_normalize.pkl",
        model_path.parent / "vec_normalize.pkl",
        model_path.parent.parent / "vec_normalize.pkl",
    ):
        if cand.is_file():
            return cand
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distill successful MuJoCo PPO Kendama rollouts into a LeRobot v3 dataset"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/ppo_kendama_1798764549/best/best_model.zip"),
        help="Path to trained Track 1 SB3 PPO .zip teacher",
    )
    parser.add_argument("--vecnorm", type=Path, default=None, help="Path to VecNormalize .pkl (auto-inferred if omitted)")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH)
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID)
    parser.add_argument("--base-pose", type=Path, default=DEFAULT_BASE_POSE_PATH)
    parser.add_argument("--base-pose-key", type=str, default=None)
    parser.add_argument("--joint-signs", type=str, default="-1,1,1")

    parser.add_argument("--out", type=Path, default=Path("data/kendama_sim_demos"), help="Local dataset output directory")
    parser.add_argument("--repo-id", type=str, default="local/so101_kendama_sim", help="LeRobot dataset repo_id metadata")
    parser.add_argument("--append", action="store_true", help="Append to an existing LeRobot dataset at --out")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing directory at --out")

    parser.add_argument("--episodes", type=int, default=60, help="Target number of successful catch episodes to save")
    parser.add_argument("--max-attempts", type=int, default=None, help="Maximum rollout attempts (default: 4x episodes)")
    parser.add_argument("--episode-seconds", type=float, default=5.0)
    parser.add_argument("--no-domain-rand", action="store_true", help="Disable physics DR during teacher rollouts")
    parser.add_argument(
        "--visual-dr",
        choices=list(VALID_VISUAL_DR_MODES),
        default="real_matched",
        help="Visual domain randomization mode for rendered front_cam frames",
    )
    parser.add_argument("--camera", choices=["front_cam", "side_cam", "iso_cam"], default="front_cam")
    parser.add_argument("--width", type=int, default=DEFAULT_IMAGE_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_IMAGE_HEIGHT)
    parser.add_argument("--task", type=str, default=DEFAULT_TASK_PROMPT)
    parser.add_argument("--no-video", action="store_true", help="Store raw images instead of MP4 videos")
    parser.add_argument("--stochastic-prob", type=float, default=0.0, help="Fraction of rollouts using stochastic PPO actions for trajectory diversity")
    parser.add_argument("--preview-mp4", type=Path, default=None, help="Optional MP4 path showing first 5 saved episodes as seen by the VLA")
    parser.add_argument("--seed", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from lerobot.datasets import LeRobotDataset
    from stable_baselines3 import PPO

    if not args.model.is_file():
        raise FileNotFoundError(f"Teacher PPO model not found: {args.model}")

    joint_signs = parse_joint_signs(args.joint_signs)
    base_pose_by_name = load_base_pose_by_name(args.base_pose, base_pose_key=args.base_pose_key)

    obs_mode, history_len, max_speed_deg_s, pitch_limit_deg = infer_obs_config(
        args.model, None, None, None, None
    )
    teacher = PPO.load(str(args.model), device="cpu")
    if teacher.observation_space.shape == (12,) and history_len == 1 and obs_mode != "full_3d":
        obs_mode = "full_3d"
    vecnorm_path = find_vecnorm_path(args.model, args.vecnorm)
    normalizer = ObsNormalizer(vecnorm_path)

    print(
        f"[CollectSim] Teacher={args.model} | obs_mode={obs_mode}, hist={history_len}, "
        f"speed={max_speed_deg_s:.0f} deg/s, pitch=+/-{pitch_limit_deg:.0f} deg"
    )
    print(
        f"[CollectSim] Target={args.episodes} catches | physics_dr={not args.no_domain_rand} | "
        f"visual_dr={args.visual_dr} | cam={args.camera} ({args.width}x{args.height})"
    )

    if args.out.exists():
        if args.append:
            pass
        elif args.overwrite:
            shutil.rmtree(args.out)
        else:
            raise FileExistsError(
                f"Output directory '{args.out}' already exists. Pass --overwrite or --append."
            )

    env = SO101KendamaEnv(
        xml_path=args.xml,
        control_hz=DEFAULT_FPS,
        max_episode_seconds=args.episode_seconds,
        domain_rand=not args.no_domain_rand,
        obs_mode=obs_mode,
        history_len=history_len,
        max_speed_deg_s=max_speed_deg_s,
        pitch_limit_deg=pitch_limit_deg,
        render_mode=None,
        camera_name=args.camera,
        robot_id=args.robot_id,
        base_pose_path=args.base_pose,
        base_pose_key=args.base_pose_key,
    )
    renderer = mujoco.Renderer(env.model, height=args.height, width=args.width)
    vdr = VisualDomainRandomizer(env.model, camera_name=args.camera)

    features = build_dataset_features(
        height=args.height,
        width=args.width,
        use_videos=not args.no_video,
    )
    if args.append and args.out.exists():
        dataset = LeRobotDataset.resume(
            repo_id=args.repo_id,
            root=args.out,
            batch_encoding_size=1,
        )
        print(f"[CollectSim] Resuming dataset at {args.out} (existing episodes={dataset.num_episodes})")
    else:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=DEFAULT_FPS,
            features=features,
            root=args.out,
            robot_type="so101_follower",
            use_videos=not args.no_video,
            batch_encoding_size=1,
        )

    rng = np.random.default_rng(args.seed)
    max_attempts = args.max_attempts if args.max_attempts is not None else max(args.episodes * 4, 20)
    saved_episodes = 0
    attempts = 0
    outcomes: Counter[str] = Counter()
    saved_lengths: list[int] = []
    preview_frames: list[np.ndarray] = []
    t_global = time.perf_counter()

    try:
        while saved_episodes < args.episodes and attempts < max_attempts:
            attempts += 1
            ep_seed = int(args.seed + attempts * 17)
            obs, _ = env.reset(seed=ep_seed)
            vdr.randomize_episode(args.visual_dr, rng)
            deterministic = bool(rng.random() >= args.stochastic_prob)

            ep_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            caught = False
            outcome = "unknown"

            while True:
                # Capture state and upright RGB observation BEFORE stepping the action
                state_deg = sim_joints_to_real_deg(
                    env.data.qpos[env._qpos_idx],
                    float(env.data.qpos[env._wrist_qpos_adr]),
                    base_pose_by_name,
                    joint_signs=joint_signs,
                )
                renderer.update_scene(env.data, camera=args.camera)
                frame_rgb = vdr.augment_rgb_frame(renderer.render(), args.visual_dr, rng)

                norm_obs = normalizer.normalize(obs)
                action_rl, _ = teacher.predict(norm_obs, deterministic=deterministic)
                obs, _reward, terminated, truncated, info = env.step(action_rl)

                # Record the exact commanded target degrees produced for this step
                action_deg = sim_joints_to_real_deg(
                    env._cmd_targets,
                    float(env._wrist_ctrl),
                    base_pose_by_name,
                    joint_signs=joint_signs,
                )
                ep_buffer.append((state_deg, action_deg, frame_rgb))

                if terminated or truncated:
                    caught = bool(info.get("caught", False))
                    outcome = str(info.get("outcome", "catch" if caught else "unknown"))
                    break

            outcomes[outcome] += 1
            if not caught:
                if attempts % 10 == 0:
                    print(
                        f"  [Attempt {attempts:3d}] saved={saved_episodes}/{args.episodes} "
                        f"last={outcome} outcomes={dict(outcomes)}"
                    )
                continue

            # Write successful episode frames into the LeRobot dataset
            for state_deg, action_deg, frame_rgb in ep_buffer:
                dataset.add_frame(
                    {
                        STATE_KEY: state_deg,
                        ACTION_KEY: action_deg,
                        IMAGE_KEY: frame_rgb,
                        "task": args.task,
                    }
                )
            dataset.save_episode()
            saved_episodes += 1
            saved_lengths.append(len(ep_buffer))

            if args.preview_mp4 is not None and saved_episodes <= 5:
                for step_i, (_, _, frame_rgb) in enumerate(ep_buffer):
                    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    hud = f"demo {saved_episodes}  t={step_i / DEFAULT_FPS:.2f}s"
                    cv2.putText(bgr, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
                    cv2.putText(bgr, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1)
                    preview_frames.append(bgr)

            elapsed = time.perf_counter() - t_global
            print(
                f"  [Saved {saved_episodes:3d}/{args.episodes}] attempt={attempts:3d} "
                f"frames={len(ep_buffer):3d} ({len(ep_buffer) / DEFAULT_FPS:.2f}s) "
                f"catch_rate={100.0 * saved_episodes / attempts:.1f}% elapsed={elapsed:.1f}s"
            )
    finally:
        renderer.close()
        env.close()
        if dataset.num_episodes > 0:
            dataset.finalize()
            print(
                f"[CollectSim] Finalized LeRobot dataset at {args.out.resolve()} "
                f"(episodes={dataset.num_episodes}, frames={dataset.num_frames})"
            )

    if args.preview_mp4 is not None and preview_frames:
        args.preview_mp4.parent.mkdir(parents=True, exist_ok=True)
        h, w = preview_frames[0].shape[:2]
        writer = cv2.VideoWriter(
            str(args.preview_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(DEFAULT_FPS), (w, h)
        )
        try:
            for f in preview_frames:
                writer.write(f)
        finally:
            writer.release()
        print(f"[CollectSim] Saved preview video to {args.preview_mp4.resolve()}")

    summary = {
        "teacher_model": str(args.model),
        "vecnorm": str(vecnorm_path) if vecnorm_path else None,
        "obs_mode": obs_mode,
        "history_len": history_len,
        "max_speed_deg_s": max_speed_deg_s,
        "pitch_limit_deg": pitch_limit_deg,
        "physics_dr": not args.no_domain_rand,
        "visual_dr": args.visual_dr,
        "camera": args.camera,
        "width": args.width,
        "height": args.height,
        "fps": DEFAULT_FPS,
        "task": args.task,
        "attempts": attempts,
        "saved_episodes": saved_episodes,
        "catch_rate": float(saved_episodes / max(1, attempts)),
        "mean_episode_frames": float(np.mean(saved_lengths)) if saved_lengths else 0.0,
        "outcomes": dict(outcomes),
    }
    summary_path = args.out / "collection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[CollectSim] Summary saved to {summary_path}")

    if saved_episodes < args.episodes:
        print(
            f"[CollectSim] WARNING: Collected {saved_episodes}/{args.episodes} catches "
            f"after {attempts} attempts."
        )


if __name__ == "__main__":
    main()
