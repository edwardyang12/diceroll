"""Evaluate Track 1 in MuJoCo: open-loop resonant pump sanity check OR trained PPO policy."""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from common.robot_interface import DEFAULT_ROBOT_ID
from sim_rl.env_kendama import DEFAULT_XML_PATH, SO101KendamaEnv


def run_open_loop_pump(
    xml_path: Path,
    freq_hz: float = 0.90,
    amp_deg: float = 25.0,
    duration_s: float = 5.0,
    render: bool = False,
    robot_id: str = DEFAULT_ROBOT_ID,
    calibration_path: Path | None = None,
    base_pose_path: Path | None = None,
    base_pose_key: str | None = None,
    safety_margin_deg: float = 8.0,
) -> None:
    """Verify that the MuJoCo physics reproduces the real SO-101 0.90 Hz resonant swing-up."""
    env = SO101KendamaEnv(
        xml_path=xml_path,
        control_hz=50,
        max_episode_seconds=duration_s,
        domain_rand=False,
        render_mode="human" if render else None,
        robot_id=robot_id,
        calibration_path=calibration_path,
        base_pose_path=base_pose_path,
        base_pose_key=base_pose_key,
        safety_margin_deg=safety_margin_deg,
    )
    print(f"[Guardrails] calibration={env.calibration_file}")
    print(f"[Guardrails] active relative limits (deg)={env.active_limits_deg}")
    obs, _ = env.reset(seed=0)
    dt = env.control_dt
    amp_rad = math.radians(amp_deg)

    max_rel_rim_z = -1.0
    prev_target_pan = 0.0

    for step in range(env.max_steps):
        t = step * dt
        ramp = min(1.0, t * freq_hz * 2.0)
        desired_pan = ramp * amp_rad * math.sin(2.0 * math.pi * freq_hz * t)
        delta_pan = desired_pan - prev_target_pan
        prev_target_pan = desired_pan

        action = np.array([delta_pan / env.max_step_rad, 0.0, 0.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        max_rel_rim_z = max(max_rel_rim_z, float(info["ball_rel_rim_z"]))
        if render:
            time.sleep(dt)
        if terminated or truncated:
            break

    env.close()
    print(
        f"[Pump Check] freq={freq_hz:.2f} Hz, amp={amp_deg:.1f} deg -> "
        f"max ball height rel. to cup rim = {max_rel_rim_z * 100.0:+.1f} cm "
        f"(0.0 cm = cup rim height)"
    )


def run_ppo_eval(
    xml_path: Path,
    model_path: Path,
    vecnorm_path: Path | None,
    episodes: int = 20,
    domain_rand: bool = True,
    render: bool = False,
    seed: int = 123,
    robot_id: str = DEFAULT_ROBOT_ID,
    calibration_path: Path | None = None,
    base_pose_path: Path | None = None,
    base_pose_key: str | None = None,
    safety_margin_deg: float = 8.0,
) -> None:
    """Evaluate a trained SB3 PPO policy with full failure-mode breakdown."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    raw_env = SO101KendamaEnv(
        xml_path=xml_path,
        control_hz=50,
        max_episode_seconds=5.0,
        domain_rand=domain_rand,
        render_mode="human" if render else None,
        robot_id=robot_id,
        calibration_path=calibration_path,
        base_pose_path=base_pose_path,
        base_pose_key=base_pose_key,
        safety_margin_deg=safety_margin_deg,
    )
    vec_env = DummyVecEnv([lambda: raw_env])
    if vecnorm_path is not None and vecnorm_path.exists():
        vec_env = VecNormalize.load(str(vecnorm_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False

    model = PPO.load(str(model_path), env=vec_env)

    outcomes: Counter[str] = Counter()
    max_heights: list[float] = []
    returns: list[float] = []

    for ep in range(episodes):
        vec_env.seed(seed + ep)
        obs = vec_env.reset()
        ep_ret = 0.0
        ep_info: dict = {}

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, infos = vec_env.step(action)
            ep_ret += float(reward[0])
            ep_info = infos[0]
            if render:
                time.sleep(raw_env.control_dt)
            if done[0]:
                break

        outcome = ep_info.get("outcome", "catch" if ep_info.get("caught") else "unknown")
        outcomes[outcome] += 1
        max_heights.append(float(ep_info.get("max_ball_rel_rim_z", -1.0)))
        returns.append(ep_ret)
        print(
            f"  Episode {ep + 1:2d}/{episodes}: outcome={outcome:<18s} "
            f"max_rim_z={max_heights[-1] * 100:+5.1f} cm  return={ep_ret:+7.1f}"
        )

    vec_env.close()

    catches = outcomes["catch"]
    print("\n=== TRACK 1 SIM EVALUATION SUMMARY ===")
    print(f"Catch Success Rate : {catches}/{episodes} ({100.0 * catches / max(1, episodes):.1f}%)")
    print(f"Mean Max Rim Height: {np.mean(max_heights) * 100:+.1f} cm")
    print(f"Mean Episode Return: {np.mean(returns):+.1f}")
    print("Failure Breakdown  :", dict(outcomes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Track 1 MuJoCo Kendama env / PPO")
    parser.add_argument("--mode", choices=["pump", "ppo"], default="pump")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH)
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID)
    parser.add_argument("--calibration-path", type=Path, default=None)
    parser.add_argument("--base-pose", type=Path, default=None)
    parser.add_argument("--base-pose-key", type=str, default=None)
    parser.add_argument("--safety-margin-deg", type=float, default=8.0)
    parser.add_argument("--freq", type=float, default=0.90)
    parser.add_argument("--amp", type=float, default=25.0)
    parser.add_argument("--model", type=Path, default=Path("runs/ppo_kendama/best/best_model.zip"))
    parser.add_argument("--vecnorm", type=Path, default=Path("runs/ppo_kendama/best_vec_normalize.pkl"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--no-domain-rand", action="store_true")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    if args.mode == "pump":
        run_open_loop_pump(
            args.xml,
            freq_hz=args.freq,
            amp_deg=args.amp,
            render=args.render,
            robot_id=args.robot_id,
            calibration_path=args.calibration_path,
            base_pose_path=args.base_pose,
            base_pose_key=args.base_pose_key,
            safety_margin_deg=args.safety_margin_deg,
        )
    else:
        run_ppo_eval(
            xml_path=args.xml,
            model_path=args.model,
            vecnorm_path=args.vecnorm,
            episodes=args.episodes,
            domain_rand=not args.no_domain_rand,
            render=args.render,
            robot_id=args.robot_id,
            calibration_path=args.calibration_path,
            base_pose_path=args.base_pose,
            base_pose_key=args.base_pose_key,
            safety_margin_deg=args.safety_margin_deg,
        )


if __name__ == "__main__":
    main()
