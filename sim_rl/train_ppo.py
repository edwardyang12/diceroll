"""Stable-Baselines3 PPO training script for Track 1 (SO-101 Kendama Sim-to-Real RL)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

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
from sim_rl.env_kendama import DEFAULT_XML_PATH, OBS_MODES, SO101KendamaEnv


def format_duration(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def resolve_device(device_arg: str, use_gpu: bool) -> str:
    """Resolve PyTorch training device with explicit GPU validation when --gpu is set."""
    cuda_ok = torch.cuda.is_available()
    if use_gpu:
        if not cuda_ok:
            raise RuntimeError(
                "--gpu was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build or run with --device cpu."
            )
        device = "cuda"
    elif device_arg == "auto":
        device = "cuda" if cuda_ok else "cpu"
    else:
        if device_arg.startswith("cuda") and not cuda_ok:
            raise RuntimeError(
                f"--device {device_arg} was requested, but torch.cuda.is_available() is False."
            )
        device = device_arg

    if device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else 0
        gpu_name = torch.cuda.get_device_name(idx)
        print(f"[Device] Using {device} ({gpu_name})")
    else:
        print(f"[Device] Using {device} (CUDA available: {cuda_ok})")
    return device


def init_wandb_run(args: argparse.Namespace, run_name: str, save_dir: Path, device: str) -> Any:
    """Initialize a Weights & Biases run when --wandb is passed."""
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "--wandb was enabled, but `wandb` is not installed in this environment. "
            "Install it manually (e.g. `pip install wandb`) and re-run."
        ) from exc

    config = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
    }
    config["resolved_device"] = device
    config["run_name"] = run_name
    config["save_dir"] = str(save_dir)

    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        tags=args.wandb_tags,
        name=run_name,
        dir=str(save_dir),
        config=config,
        sync_tensorboard=bool(importlib.util.find_spec("tensorboard")),
    )
    print(f"[WandB] Logging to project='{args.wandb_project}' run='{run_name}'")
    return run


def make_env(
    rank: int,
    seed: int,
    xml_path: Path,
    domain_rand: bool,
    obs_mode: str,
    history_len: int,
    max_speed_deg_s: float,
    pitch_limit_deg: float,
    max_episode_seconds: float,
    robot_id: str,
    calibration_path: Path | None,
    base_pose_path: Path | None,
    base_pose_key: str | None,
    safety_margin_deg: float,
) -> Callable[[], SO101KendamaEnv]:
    def _init() -> SO101KendamaEnv:
        # Prevent OpenMP / BLAS thread oversubscription across parallel MuJoCo workers
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

        env = SO101KendamaEnv(
            xml_path=xml_path,
            control_hz=50,
            max_episode_seconds=max_episode_seconds,
            domain_rand=domain_rand,
            obs_mode=obs_mode,
            history_len=history_len,
            max_speed_deg_s=max_speed_deg_s,
            pitch_limit_deg=pitch_limit_deg,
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
    """Logs SPS, ETA, rolling catch rate, max ball height, WandB metrics, and VecNormalize stats."""

    def __init__(
        self,
        save_dir: Path,
        total_timesteps: int,
        wandb_run: Any = None,
        window: int = 100,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.save_dir = save_dir
        self.total_timesteps = total_timesteps
        self.wandb_run = wandb_run
        self._catches: deque[float] = deque(maxlen=window)
        self._max_heights: deque[float] = deque(maxlen=window)
        self._start_time = 0.0
        self._start_timesteps = 0
        self._last_time = 0.0
        self._last_timesteps = 0
        self._target_timesteps = total_timesteps

    def _on_training_start(self) -> None:
        now = time.perf_counter()
        self._start_time = now
        self._last_time = now
        self._start_timesteps = self.num_timesteps
        self._last_timesteps = self.num_timesteps
        self._target_timesteps = self._start_timesteps + self.total_timesteps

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
        now = time.perf_counter()
        elapsed_total = max(1e-6, now - self._start_time)
        elapsed_recent = max(1e-6, now - self._last_time)

        steps_total = self.num_timesteps - self._start_timesteps
        steps_recent = self.num_timesteps - self._last_timesteps
        avg_sps = steps_total / elapsed_total
        inst_sps = steps_recent / elapsed_recent

        remaining = max(0, self._target_timesteps - self.num_timesteps)
        eta_s = remaining / max(avg_sps, 1e-6)
        pct = 100.0 * min(1.0, steps_total / max(1, self.total_timesteps))

        self.logger.record("time/inst_sps", inst_sps)
        self.logger.record("time/avg_sps", avg_sps)
        self.logger.record("time/eta_seconds", eta_s)

        catch_rate = float(np.mean(self._catches)) if self._catches else None
        mean_max_z = float(np.mean(self._max_heights)) if self._max_heights else None

        if self.wandb_run is not None:
            wb_metrics: dict[str, Any] = {
                "train/inst_sps": inst_sps,
                "train/avg_sps": avg_sps,
                "train/eta_seconds": eta_s,
                "train/progress_pct": pct,
            }
            if catch_rate is not None:
                wb_metrics["train/catch_rate"] = catch_rate
            if mean_max_z is not None:
                wb_metrics["train/mean_max_rel_rim_z_m"] = mean_max_z
            self.wandb_run.log(wb_metrics, step=self.num_timesteps)

        if self.verbose >= 1:
            catch_str = f"{100.0 * catch_rate:5.1f}%" if catch_rate is not None else "  n/a"
            rim_str = f"{100.0 * mean_max_z:+5.1f} cm" if mean_max_z is not None else "    n/a"
            print(
                f"[Train] {self.num_timesteps:>9,}/{self._target_timesteps:,} ({pct:5.1f}%) | "
                f"SPS: {inst_sps:6.0f} (avg {avg_sps:6.0f}) | ETA: {format_duration(eta_s)} | "
                f"catch: {catch_str} | max_rim_z: {rim_str}",
                flush=True,
            )

        self._last_time = now
        self._last_timesteps = self.num_timesteps

        vec_env = self.model.get_env()
        if isinstance(vec_env, VecNormalize):
            vec_env.save(str(self.save_dir / "vec_normalize.pkl"))


class SyncEvalCallback(EvalCallback):
    """EvalCallback that syncs VecNormalize stats, logs eval metrics/videos to WandB, and saves MP4s."""

    def __init__(
        self,
        *args,
        save_dir: Path,
        wandb_run: Any = None,
        record_video: bool = True,
        video_every_n_evals: int = 1,
        video_camera: str = "side_cam",
        video_env_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.save_dir = save_dir
        self.wandb_run = wandb_run
        self.record_video = record_video
        self.video_every_n_evals = max(1, video_every_n_evals)
        self.video_camera = video_camera
        self.video_env_kwargs = dict(video_env_kwargs or {})
        self._eval_count = 0

    def _record_eval_video(self) -> Path | None:
        try:
            import cv2
        except ImportError:
            print("[Eval Video] Skipping video recording because opencv-python (cv2) is not installed.")
            return None

        video_dir = self.save_dir / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        out_path = video_dir / f"eval_{self.num_timesteps:09d}.mp4"

        env = SO101KendamaEnv(
            render_mode="rgb_array",
            camera_name=self.video_camera,
            **self.video_env_kwargs,
        )
        writer = None
        frames_written = 0
        last_info: dict[str, Any] = {}

        try:
            obs, _ = env.reset(seed=2000 + self._eval_count)
            while True:
                if isinstance(self.eval_env, VecNormalize):
                    policy_obs = self.eval_env.normalize_obs(obs)
                else:
                    policy_obs = obs

                action, _ = self.model.predict(policy_obs, deterministic=self.deterministic)
                obs, _reward, terminated, truncated, info = env.step(action)
                last_info = info

                frame_rgb = env.render()
                if frame_rgb is not None:
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    if writer is None:
                        h, w = frame_bgr.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(out_path), fourcc, float(env.control_hz), (w, h))

                    t_s = env.steps * env.control_dt
                    rim_cm = float(info.get("ball_rel_rim_z", 0.0)) * 100.0
                    status = "CAUGHT!" if info.get("caught") else ("IN CUP" if info.get("in_cup") else "SWING")
                    hud = f"step={self.num_timesteps:,}  t={t_s:.2f}s  rim_z={rim_cm:+5.1f}cm  {status}"
                    cv2.putText(frame_bgr, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 3)
                    cv2.putText(frame_bgr, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    writer.write(frame_bgr)
                    frames_written += 1

                if terminated or truncated:
                    break

            outcome = last_info.get("outcome", "catch" if last_info.get("caught") else "unknown")
            max_rim_cm = float(last_info.get("max_ball_rel_rim_z", -1.0)) * 100.0
            print(
                f"[Eval Video] Saved {out_path} "
                f"(outcome={outcome}, max_rim_z={max_rim_cm:+.1f} cm, frames={frames_written})",
                flush=True,
            )
            return out_path if frames_written > 0 else None
        except Exception as exc:
            print(f"[Eval Video] Warning: failed to render video ({exc})", flush=True)
            return None
        finally:
            if writer is not None:
                writer.release()
            env.close()

    def _on_step(self) -> bool:
        will_eval = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        if will_eval:
            if isinstance(self.training_env, VecNormalize) and isinstance(self.eval_env, VecNormalize):
                self.eval_env.obs_rms = self.training_env.obs_rms
                self.eval_env.ret_rms = self.training_env.ret_rms

        prev_best = self.best_mean_reward
        res = super()._on_step()

        if will_eval:
            self._eval_count += 1
            if self.best_mean_reward > prev_best and isinstance(self.training_env, VecNormalize):
                self.training_env.save(str(self.save_dir / "best_vec_normalize.pkl"))

            video_path: Path | None = None
            if self.record_video and (self._eval_count % self.video_every_n_evals == 0):
                video_path = self._record_eval_video()

            if self.wandb_run is not None:
                import wandb

                wb_eval: dict[str, Any] = {
                    "eval/mean_reward": float(self.last_mean_reward),
                }
                if len(self.evaluations_successes) > 0:
                    wb_eval["eval/catch_rate"] = float(np.mean(self.evaluations_successes[-1]))
                if len(self.evaluations_length) > 0:
                    wb_eval["eval/mean_ep_length"] = float(np.mean(self.evaluations_length[-1]))
                if video_path is not None and video_path.exists():
                    wb_eval["eval/video"] = wandb.Video(str(video_path), fps=50, format="mp4")
                self.wandb_run.log(wb_eval, step=self.num_timesteps)

        return res


def parse_args() -> argparse.Namespace:
    default_n_envs = min(16, max(4, (os.cpu_count() or 8) // 2))
    parser = argparse.ArgumentParser(description="Train PPO on SO-101 Kendama MuJoCo env")
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML_PATH)
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID, help="LeRobot calibration ID")
    parser.add_argument("--calibration-path", type=Path, default=None, help="Explicit calibration JSON path")
    parser.add_argument("--base-pose", type=Path, default=None, help="Optional JSON with kendama starting pose")
    parser.add_argument("--base-pose-key", type=str, default=None, help="Key inside multi-pose JSON")
    parser.add_argument("--safety-margin-deg", type=float, default=8.0, help="Inward buffer from calibrated limits")
    parser.add_argument(
        "--obs-mode",
        choices=list(OBS_MODES),
        default="front_2d",
        help="Observation projection: front_2d (single front cam), side_2d (single side cam), or full_3d",
    )
    parser.add_argument(
        "--history-len",
        type=int,
        default=1,
        help="1 = single frame w/ velocities (default); >1 (e.g. 4-6) = position+prev_action history stack",
    )
    parser.add_argument(
        "--max-speed-deg-s",
        type=float,
        default=180.0,
        help="Loaded STS3215 servo speed cap in deg/s (default 180 vs 270 no-load)",
    )
    parser.add_argument(
        "--pitch-limit-deg",
        type=float,
        default=18.0,
        help="Relative excursion cap (+/- deg) for shoulder_lift & elbow_flex (18 deg prevents unobservable X-depth whipping in front_2d)",
    )

    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--n-envs", type=int, default=default_n_envs, help="Parallel vectorized envs (try 16-32 on 32-core CPU)")
    parser.add_argument("--episode-seconds", type=float, default=5.0)
    parser.add_argument("--no-domain-rand", action="store_true", help="Disable domain randomization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--lr-schedule", choices=["linear", "constant"], default="linear", help="Decay LR down to 0.1*lr")
    parser.add_argument("--gamma", type=float, default=0.995, help="Discount factor (0.995 supports multi-cycle pumping)")
    parser.add_argument("--n-steps", type=int, default=512, help="Rollout steps per env")
    parser.add_argument("--batch-size", type=int, default=1024, help="PPO minibatch size (1024-2048 recommended for 24 envs)")
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--ent-coef", type=float, default=0.003, help="Entropy bonus coefficient")
    parser.add_argument("--target-kl", type=float, default=0.02, help="Early-stop PPO epochs if approx_kl exceeds 1.5*target_kl (<=0 disables)")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda, cuda:0, or auto")
    parser.add_argument("--gpu", action="store_true", help="Require CUDA GPU (shorthand for --device cuda)")

    parser.add_argument("--eval-freq", type=int, default=50_000, help="Total env timesteps between evaluations")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Number of episodes per eval")
    parser.add_argument("--no-eval-video", action="store_true", help="Disable MP4 video rendering during eval")
    parser.add_argument("--video-every-n-evals", type=int, default=1, help="Record an eval video every N evals")
    parser.add_argument("--video-camera", choices=["side_cam", "front_cam", "iso_cam"], default="iso_cam")

    parser.add_argument("--runs-root", type=Path, default=Path("runs"), help="Parent directory for timestamped runs")
    parser.add_argument("--run-name", type=str, default=None, help="Run name (default: ppo_kendama_<unix_time>)")
    parser.add_argument("--save-dir", type=Path, default=None, help="Explicit output dir (overrides --runs-root/--run-name)")
    parser.add_argument("--resume", type=Path, default=None, help="Path to existing .zip checkpoint")

    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="so101-kendama-rl")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-tags", type=str, nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_unix = int(time.time())
    run_name = args.run_name or f"ppo_kendama_{run_unix}"
    save_dir = args.save_dir if args.save_dir is not None else (args.runs_root / run_name)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Run] Output directory: {save_dir.resolve()}")

    domain_rand = not args.no_domain_rand
    device = resolve_device(args.device, args.gpu)
    wandb_run = init_wandb_run(args, run_name=run_name, save_dir=save_dir, device=device)

    tb_log = str(save_dir / "tb") if importlib.util.find_spec("tensorboard") else None
    if tb_log is None:
        print("[Logger] tensorboard not installed; skipping TensorBoard log files (stdout SPS/ETA active).")

    # Save run configuration metadata for reproducibility
    run_meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    run_meta.update({"run_name": run_name, "run_unix": run_unix, "resolved_device": device})
    (save_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    env_fns = [
        make_env(
            i,
            args.seed,
            args.xml,
            domain_rand,
            args.obs_mode,
            args.history_len,
            args.max_speed_deg_s,
            args.pitch_limit_deg,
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

    # Locate VecNormalize stats next to --resume checkpoint if resuming
    resume_vecnorm = None
    if args.resume is not None:
        for cand in (
            args.resume.parent / "vec_normalize.pkl",
            args.resume.parent.parent / "best_vec_normalize.pkl",
            args.resume.parent.parent / "vec_normalize.pkl",
            save_dir / "vec_normalize.pkl",
        ):
            if cand.is_file():
                resume_vecnorm = cand
                break

    if resume_vecnorm is not None:
        print(f"[Resume] Loading VecNormalize stats from {resume_vecnorm}")
        train_env = VecNormalize.load(str(resume_vecnorm), base_vec)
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
                args.obs_mode,
                args.history_len,
                args.max_speed_deg_s,
                args.pitch_limit_deg,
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

    lr_fn: float | Callable[[float], float]
    if args.lr_schedule == "linear":
        base_lr = float(args.lr)
        lr_fn = lambda progress_remaining: base_lr * (0.1 + 0.9 * progress_remaining)
    else:
        lr_fn = float(args.lr)

    if args.resume is not None:
        print(f"[Resume] Loading PPO model from {args.resume} ...")
        model = PPO.load(str(args.resume), env=train_env, device=device)
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=lr_fn,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            target_kl=(args.target_kl if args.target_kl > 0 else None),
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tb_log,
            seed=args.seed,
            device=device,
            verbose=1,
        )

    video_env_kwargs = dict(
        xml_path=args.xml,
        control_hz=50,
        max_episode_seconds=args.episode_seconds,
        domain_rand=domain_rand,
        obs_mode=args.obs_mode,
        history_len=args.history_len,
        max_speed_deg_s=args.max_speed_deg_s,
        pitch_limit_deg=args.pitch_limit_deg,
        robot_id=args.robot_id,
        calibration_path=args.calibration_path,
        base_pose_path=args.base_pose,
        base_pose_key=args.base_pose_key,
        safety_margin_deg=args.safety_margin_deg,
    )

    callbacks = CallbackList(
        [
            KendamaMetricsCallback(
                save_dir=save_dir,
                total_timesteps=args.total_timesteps,
                wandb_run=wandb_run,
                window=100,
            ),
            CheckpointCallback(
                save_freq=max(1, 100_000 // args.n_envs),
                save_path=str(save_dir / "checkpoints"),
                name_prefix="ppo_kendama",
            ),
            SyncEvalCallback(
                eval_env,
                save_dir=save_dir,
                wandb_run=wandb_run,
                record_video=not args.no_eval_video,
                video_every_n_evals=args.video_every_n_evals,
                video_camera=args.video_camera,
                video_env_kwargs=video_env_kwargs,
                best_model_save_path=str(save_dir / "best"),
                log_path=str(save_dir / "eval_logs"),
                eval_freq=max(1, args.eval_freq // args.n_envs),
                n_eval_episodes=args.eval_episodes,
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
        model.save(str(save_dir / "final_model"))
        train_env.save(str(save_dir / "vec_normalize.pkl"))
        train_env.close()
        eval_env.close()
        if wandb_run is not None:
            wandb_run.finish()
        print(f"Saved final model and VecNormalize stats to {save_dir.resolve()}")


if __name__ == "__main__":
    main()
