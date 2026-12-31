"""Stable-Baselines3 PPO training script for Track 1 (SO-101 Kendama Sim-to-Real RL)."""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path
from typing import Callable

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from common.robot_interface import DEFAULT_ROBOT_ID
from sim_rl.env_kendama import DEFAULT_XML_PATH, SO101KendamaEnv


def make_env(
    rank: int,
    seed: int,
    xml_path: Path,
    domain_rand: bool,
    max_episode_seconds: float,
    robot_id: str,
    calibration_path: Path | None,
    base_pose_path: Path | None,
    base_pose_key: str | None,
    safety_margin_deg: float,
) -> Callable[[], SO101KendamaEnv]:
    def _init() -> SO101KendamaEnv:
        env = SO101KendamaEnv(
            xml_path=xml_path,
            control_hz=50,
            max_episode_seconds=max_episode_seconds,
            domain_rand=domain_rand,
            robot_id=robot_id,
            calibration_path=calibration_path,
            base_pose_path=base_pose_path,
            base_pose_key=base_pose_key,
            safety_margin_deg=safety_margin_deg,
        )
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed)
    return _init


class KendamaMetricsCallback(BaseCallback):
    """Logs rolling catch rate, max ball height, and syncs VecNormalize stats."""

    def __init__(self, save_dir: Path, window: int = 100, verbose: int = 1) -> None:
        super().__init__(verbose=verbose)
        self.save_dir = save_dir
        self._catches: deque[float] = deque(maxlen=window)
        self._max_heights: deque[float] = deque(maxlen=window)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done:
                self._catches.append(1.0 if info.get("caught", False) else 0.0)
                if "max_ball_rel_rim_z" in info:
                    self._max_heights.append(float(info["max_ball_rel_rim_z"]))

        if self._catches:
            self.logger.record("kendama/catch_rate", float(np.mean(self._catches)))
        if self._max_heights:
            self.logger.record("kendama/mean_max_rel_rim_z_m", float(np.mean(self._max_heights)))
        return True

    def _on_rollout_end(self) -> None:
        vec_env = self.model.get_env()
        if isinstance(vec_env, VecNormalize):
            vec_env.save(str(self.save_dir / "vec_normalize.pkl"))


class SyncEvalCallback(EvalCallback):
    """EvalCallback that syncs observation normalization stats before each eval."""

    def __init__(self, *args, save_dir: Path, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.save_dir = save_dir

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if isinstance(self.training_env, VecNormalize) and isinstance(self.eval_env, VecNormalize):
                self.eval_env.obs_rms = self.training_env.obs_rms
                self.eval_env.ret_rms = self.training_env.ret_rms
        prev_best = self.best_mean_reward
        res = super()._on_step()
        if self.best_mean_reward > prev_best and isinstance(self.training_env, VecNormalize):
            self.training_env.save(str(self.save_dir / "best_vec_normalize.pkl"))
        return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on SO-101 Kendama MuJoCo env")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH)
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID, help="LeRobot calibration ID")
    parser.add_argument("--calibration-path", type=Path, default=None, help="Explicit calibration JSON path")
    parser.add_argument("--base-pose", type=Path, default=None, help="Optional JSON with kendama starting pose")
    parser.add_argument("--base-pose-key", type=str, default=None, help="Key inside multi-pose JSON")
    parser.add_argument("--safety-margin-deg", type=float, default=8.0, help="Inward buffer from calibrated limits")
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=8, help="Parallel vectorized envs")
    parser.add_argument("--episode-seconds", type=float, default=5.0)
    parser.add_argument("--no-domain-rand", action="store_true", help="Disable domain randomization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=1024, help="Rollout steps per env")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, or auto")
    parser.add_argument("--save-dir", type=Path, default=Path("runs/ppo_kendama"))
    parser.add_argument("--resume", type=Path, default=None, help="Path to existing .zip checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    domain_rand = not args.no_domain_rand

    env_fns = [
        make_env(
            i,
            args.seed,
            args.xml,
            domain_rand,
            args.episode_seconds,
            args.robot_id,
            args.calibration_path,
            args.base_pose,
            args.base_pose_key,
            args.safety_margin_deg,
        )
        for i in range(args.n_envs)
    ]
    base_vec = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    base_vec = VecMonitor(base_vec)

    vecnorm_path = args.save_dir / "vec_normalize.pkl"
    if args.resume is not None and vecnorm_path.exists():
        train_env = VecNormalize.load(str(vecnorm_path), base_vec)
        train_env.training = True
        train_env.norm_reward = True
    else:
        train_env = VecNormalize(base_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_base = DummyVecEnv(
        [
            make_env(
                1000,
                args.seed,
                args.xml,
                domain_rand,
                args.episode_seconds,
                args.robot_id,
                args.calibration_path,
                args.base_pose,
                args.base_pose_key,
                args.safety_margin_deg,
            )
        ]
    )
    eval_base = VecMonitor(eval_base)
    eval_env = VecNormalize(eval_base, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    policy_kwargs = dict(
        activation_fn=torch.nn.Tanh,
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )

    if args.resume is not None:
        print(f"Resuming PPO from {args.resume} ...")
        model = PPO.load(str(args.resume), env=train_env, device=args.device)
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(args.save_dir / "tb"),
            seed=args.seed,
            device=args.device,
            verbose=1,
        )

    callbacks = CallbackList(
        [
            KendamaMetricsCallback(save_dir=args.save_dir, window=100),
            CheckpointCallback(
                save_freq=max(1, 100_000 // args.n_envs),
                save_path=str(args.save_dir / "checkpoints"),
                name_prefix="ppo_kendama",
            ),
            SyncEvalCallback(
                eval_env,
                save_dir=args.save_dir,
                best_model_save_path=str(args.save_dir / "best"),
                log_path=str(args.save_dir / "eval_logs"),
                eval_freq=max(1, 50_000 // args.n_envs),
                n_eval_episodes=20,
                deterministic=True,
                render=False,
            ),
        ]
    )

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            reset_num_timesteps=args.resume is None,
            progress_bar=False,
        )
    finally:
        model.save(str(args.save_dir / "final_model"))
        train_env.save(str(args.save_dir / "vec_normalize.pkl"))
        train_env.close()
        eval_env.close()
        print(f"Saved final model and VecNormalize stats to {args.save_dir.resolve()}")


if __name__ == "__main__":
    main()
