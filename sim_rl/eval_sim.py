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
from sim_rl.env_kendama import DEFAULT_XML_PATH, OBS_MODES, SO101KendamaEnv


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


def infer_obs_config(
    model_path: Path,
    explicit_mode: str | None,
    explicit_history_len: int | None,
    explicit_max_speed: float | None = None,
    explicit_pitch_limit: float | None = None,
) -> tuple[str, int, float, float]:
    """Resolve (obs_mode, history_len, max_speed_deg_s, pitch_limit_deg) from CLI args or run_config.json."""
    import json

    cfg: dict = {}
    for cand in (model_path.parent / "run_config.json", model_path.parent.parent / "run_config.json"):
        if cand.is_file():
            cfg = json.loads(cand.read_text(encoding="utf-8"))
            break

    obs_mode = explicit_mode or (str(cfg["obs_mode"]) if cfg.get("obs_mode") in OBS_MODES else "front_2d")
    history_len = explicit_history_len if explicit_history_len is not None else int(cfg.get("history_len", 1))
    default_speed = float(cfg.get("max_speed_deg_s", 270.0 if cfg else 180.0))
    max_speed = float(explicit_max_speed) if explicit_max_speed is not None else default_speed
    default_pitch = float(cfg.get("pitch_limit_deg", 43.0 if cfg else 15.0))
    pitch_limit = float(explicit_pitch_limit) if explicit_pitch_limit is not None else default_pitch
    return obs_mode, history_len, max_speed, pitch_limit


def infer_obs_mode(model_path: Path, explicit_mode: str | None) -> str:
    obs_mode, _, _, _ = infer_obs_config(model_path, explicit_mode, None, None, None)
    return obs_mode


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
    obs_mode: str | None = None,
    history_len: int | None = None,
    max_speed_deg_s: float | None = None,
    pitch_limit_deg: float | None = None,
    camera_name: str = "iso_cam",
    video_path: Path | None = None,
) -> None:
    """Evaluate a trained SB3 PPO policy with full failure-mode breakdown and optional MP4 capture."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    resolved_obs_mode, resolved_hist, resolved_speed, resolved_pitch = infer_obs_config(
        model_path, obs_mode, history_len, max_speed_deg_s, pitch_limit_deg
    )
    # Peek at model obs dim so legacy 12D single-frame checkpoints auto-switch cleanly
    tmp_model = PPO.load(str(model_path), device="cpu")
    if tmp_model.observation_space.shape == (12,) and resolved_hist == 1 and resolved_obs_mode != "full_3d":
        resolved_obs_mode = "full_3d"
    print(
        f"[Eval] obs_mode={resolved_obs_mode}, history_len={resolved_hist}, "
        f"max_speed={resolved_speed:.0f} deg/s, pitch_limit=+/-{resolved_pitch:.0f} deg "
        f"(model obs shape={tmp_model.observation_space.shape})"
    )

    render_mode = "rgb_array" if video_path is not None else ("human" if render else None)
    raw_env = SO101KendamaEnv(
        xml_path=xml_path,
        control_hz=50,
        max_episode_seconds=5.0,
        domain_rand=domain_rand,
        obs_mode=resolved_obs_mode,
        history_len=resolved_hist,
        max_speed_deg_s=resolved_speed,
        pitch_limit_deg=resolved_pitch,
        render_mode=render_mode,
        camera_name=camera_name,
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

    writer = None
    cv2 = None
    if video_path is not None:
        import cv2 as _cv2

        cv2 = _cv2
        video_path.parent.mkdir(parents=True, exist_ok=True)

    outcomes: Counter[str] = Counter()
    max_heights: list[float] = []
    returns: list[float] = []

    try:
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
                if video_path is not None and cv2 is not None:
                    frame_rgb = raw_env.render()
                    if frame_rgb is not None:
                        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                        if writer is None:
                            h, w = frame_bgr.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_path), fourcc, float(raw_env.control_hz), (w, h))
                        t_s = raw_env.steps * raw_env.control_dt
                        rim_cm = float(ep_info.get("ball_rel_rim_z", 0.0)) * 100.0
                        status = "CAUGHT!" if ep_info.get("caught") else ("IN CUP" if ep_info.get("in_cup") else "SWING")
                        hud = f"ep={ep + 1}/{episodes}  t={t_s:.2f}s  rim_z={rim_cm:+5.1f}cm  {status}"
                        cv2.putText(frame_bgr, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 3)
                        cv2.putText(frame_bgr, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                        writer.write(frame_bgr)
                elif render:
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
    finally:
        if writer is not None:
            writer.release()
            print(f"[Video] Saved evaluation video to {video_path.resolve()}")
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
    parser.add_argument("--obs-mode", choices=list(OBS_MODES), default=None, help="Auto-inferred if omitted")
    parser.add_argument("--history-len", type=int, default=None, help="Auto-inferred from run_config.json if omitted")
    parser.add_argument("--max-speed-deg-s", type=float, default=None, help="Auto-inferred from run_config.json if omitted")
    parser.add_argument("--pitch-limit-deg", type=float, default=None, help="Auto-inferred from run_config.json if omitted")
    parser.add_argument("--freq", type=float, default=0.90)
    parser.add_argument("--amp", type=float, default=25.0)
    parser.add_argument("--model", type=Path, default=Path("runs/ppo_kendama/best/best_model.zip"))
    parser.add_argument("--vecnorm", type=Path, default=None, help="Auto-located next to --model if omitted")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--no-domain-rand", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--camera", choices=["side_cam", "front_cam", "iso_cam"], default="iso_cam")
    parser.add_argument("--video", type=Path, default=None, help="Optional output MP4 path for PPO eval")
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
        run_ppo_eval(
            xml_path=args.xml,
            model_path=args.model,
            vecnorm_path=vecnorm_path,
            episodes=args.episodes,
            domain_rand=not args.no_domain_rand,
            render=args.render,
            robot_id=args.robot_id,
            calibration_path=args.calibration_path,
            base_pose_path=args.base_pose,
            base_pose_key=args.base_pose_key,
            safety_margin_deg=args.safety_margin_deg,
            obs_mode=args.obs_mode,
            history_len=args.history_len,
            max_speed_deg_s=args.max_speed_deg_s,
            pitch_limit_deg=args.pitch_limit_deg,
            camera_name=args.camera,
            video_path=args.video,
        )


if __name__ == "__main__":
    main()
