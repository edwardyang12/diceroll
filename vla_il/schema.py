"""Shared Track 2 (VLA / Imitation Learning) schema, sim<->real mappings, visual DR, and unified policy loader.

All Track 2 collectors (MuJoCo PPO distillation and real-robot teacher recording) write
the exact same LeRobot v3 dataset schema so sim-only, real-only, and sim+real co-training
work interchangeably across ACT, Diffusion Policy, and SmolVLA:
  - observation.state        : float32 (6,) — SO-101 joint angles in real degrees
  - action                   : float32 (6,) — SO-101 target joint angles in real degrees
  - observation.images.front : uint8 (H, W, 3) upright front-camera RGB (MP4 video or image)
  - task                     : natural-language task prompt string
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from common.robot_interface import (
    ACTIVE_KENDAMA_JOINTS,
    JOINT_KEYS,
    JOINT_NAMES,
    load_pose_deg,
)

DEFAULT_FPS = 50
DEFAULT_IMAGE_WIDTH = 320
DEFAULT_IMAGE_HEIGHT = 240
IMAGE_KEY = "observation.images.front"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
DEFAULT_TASK_PROMPT = "Swing the ball on the string and catch it in the cup."
DEFAULT_JOINT_SIGNS = (-1.0, 1.0, 1.0)
DEFAULT_BASE_POSE_PATH = Path("kendama_base_pose.json")
VALID_VISUAL_DR_MODES = ("none", "real_matched", "full")


def build_dataset_features(
    height: int = DEFAULT_IMAGE_HEIGHT,
    width: int = DEFAULT_IMAGE_WIDTH,
    use_videos: bool = True,
) -> dict[str, dict[str, Any]]:
    """Return the canonical LeRobot v3 feature specification for SO-101 Kendama."""
    return {
        STATE_KEY: {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": list(JOINT_KEYS),
        },
        ACTION_KEY: {
            "dtype": "float32",
            "shape": (len(JOINT_NAMES),),
            "names": list(JOINT_KEYS),
        },
        IMAGE_KEY: {
            "dtype": "video" if use_videos else "image",
            "shape": (int(height), int(width), 3),
            "names": ["height", "width", "channel"],
        },
    }


def parse_joint_signs(signs_str: str) -> np.ndarray:
    """Parse comma-separated sign multipliers (+1/-1) for [pan, lift, elbow]."""
    signs = np.array([float(x.strip()) for x in signs_str.split(",")], dtype=np.float64)
    if signs.shape != (3,) or not np.all(np.isin(signs, (-1.0, 1.0))):
        raise ValueError(
            f"--joint-signs must be 3 comma-separated values of +1 or -1 for [pan, lift, elbow], got {signs_str!r}"
        )
    return signs


def load_base_pose_by_name(
    base_pose_path: str | Path = DEFAULT_BASE_POSE_PATH,
    base_pose_key: str | None = None,
) -> dict[str, float]:
    """Load the shared kendama starting pose keyed by joint name (degrees)."""
    path = Path(base_pose_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Base pose file not found: {path}. Record one with common/record_base_pose.py."
        )
    pose = load_pose_deg(path, pose_key=base_pose_key)
    for j in JOINT_NAMES:
        pose.setdefault(j, 0.0)
    return pose


def pose_dict_to_array(pose: dict[str, float]) -> np.ndarray:
    """Convert a `{joint.pos: deg}` or `{joint: deg}` dict into a float32 (6,) array."""
    out = np.zeros(len(JOINT_NAMES), dtype=np.float32)
    for idx, j in enumerate(JOINT_NAMES):
        if f"{j}.pos" in pose:
            out[idx] = float(pose[f"{j}.pos"])
        elif j in pose:
            out[idx] = float(pose[j])
    return out


def array_to_pose_keys(arr: np.ndarray) -> dict[str, float]:
    """Convert a (6,) degree array into a `{joint.pos: deg}` dict for SO101SafeRobot."""
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.shape[0] != len(JOINT_NAMES):
        raise ValueError(f"Expected {len(JOINT_NAMES)} joint targets, got shape {arr.shape}")
    return {f"{j}.pos": float(flat[idx]) for idx, j in enumerate(JOINT_NAMES)}


def sim_joints_to_real_deg(
    qpos_3_rad: np.ndarray,
    wrist_rad: float,
    base_pose_by_name: dict[str, float],
    joint_signs: np.ndarray | tuple[float, float, float] = DEFAULT_JOINT_SIGNS,
) -> np.ndarray:
    """Map MuJoCo relative radians ([pan, lift, elbow], wrist) to 6-DOF real SO-101 degrees.

    Exact inverse of `sim_rl/deploy_real.py`:
        qpos_sim_rad = deg2rad(real_deg - base_deg) * joint_signs
    so sim-distilled and real-recorded datasets share identical state/action coordinates.
    """
    signs = np.asarray(joint_signs, dtype=np.float64)
    q3 = np.asarray(qpos_3_rad, dtype=np.float64)
    out = pose_dict_to_array(base_pose_by_name).astype(np.float64)
    for i, j in enumerate(ACTIVE_KENDAMA_JOINTS):
        out[i] = float(base_pose_by_name[j]) + math.degrees(float(q3[i])) * float(signs[i])
    # Both sim (`-(lift+elbow)`) and real (`base_wrist - (d_lift + d_elbow)`) share sign +1
    out[3] = float(base_pose_by_name["wrist_flex"]) + math.degrees(float(wrist_rad))
    return out.astype(np.float32)


def real_deg_to_sim_action(
    target_deg_6: np.ndarray,
    cur_cmd_targets_rad_3: np.ndarray,
    max_step_rad: float,
    base_pose_by_name: dict[str, float],
    joint_signs: np.ndarray | tuple[float, float, float] = DEFAULT_JOINT_SIGNS,
) -> np.ndarray:
    """Convert a policy's predicted 6-DOF target degrees to MuJoCo's 3D normalized delta action."""
    signs = np.asarray(joint_signs, dtype=np.float64)
    base_active = np.array([float(base_pose_by_name[j]) for j in ACTIVE_KENDAMA_JOINTS], dtype=np.float64)
    target_active = np.asarray(target_deg_6[:3], dtype=np.float64)
    desired_rel_rad = np.deg2rad(target_active - base_active) * signs
    delta_rad = desired_rel_rad - np.asarray(cur_cmd_targets_rad_3, dtype=np.float64)
    action = np.clip(delta_rad / max(1e-6, float(max_step_rad)), -1.0, 1.0)
    return action.astype(np.float32)


def resize_rgb_if_needed(frame_rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize an HWC uint8 RGB image to `(target_h, target_w)` only when shapes differ."""
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if frame_rgb.shape[0] == target_h and frame_rgb.shape[1] == target_w:
        return frame_rgb
    interp = cv2.INTER_AREA if (frame_rgb.shape[0] > target_h or frame_rgb.shape[1] > target_w) else cv2.INTER_LINEAR
    return cv2.resize(frame_rgb, (target_w, target_h), interpolation=interp)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two MuJoCo `[w, x, y, z]` quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Small-angle XYZ Euler rotation (radians) -> `[w, x, y, z]` quaternion."""
    cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
    cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
    cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
    qx = np.array([cx, sx, 0.0, 0.0])
    qy = np.array([cy, 0.0, sy, 0.0])
    qz = np.array([cz, 0.0, 0.0, sz])
    return _quat_mul(_quat_mul(qz, qy), qx)


class VisualDomainRandomizer:
    """Visual-only domain randomizer for MuJoCo `kendama.xml` (never alters physics).

    Modes:
      - `none`        : keep nominal MuJoCo XML colors, lighting, and camera pose.
      - `real_matched`: match the real SO-101 setup (white 3D-printed arm, dark servos,
                        light cup, bright green/teal ball) + moderate camera/lighting DR.
      - `full`        : broad sim-to-real randomization over ball/arm/cup/floor colors,
                        lighting, camera pose/FOV, and camera sensor noise/exposure.
    """

    def __init__(self, model: Any, camera_name: str = "front_cam") -> None:
        import mujoco

        self.model = model
        self.camera_name = camera_name
        self._cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        self._mat_ids = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
            for name in ("arm_mat", "servo_mat", "cup_mat", "ball_mat", "grid_mat")
        }
        self._pedestal_geom_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "table_pedestal"
        )
        self._tendon_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_TENDON, "kendama_string"
        )

        # Save nominal visual state for clean restoration
        self._nom_mat_rgba = model.mat_rgba.copy()
        self._nom_geom_rgba = model.geom_rgba.copy()
        self._nom_tendon_rgba = model.tendon_rgba.copy()
        self._nom_light_pos = model.light_pos.copy()
        self._nom_light_dir = model.light_dir.copy()
        self._nom_light_diffuse = model.light_diffuse.copy()
        self._nom_light_ambient = model.light_ambient.copy()
        self._nom_cam_pos = model.cam_pos.copy()
        self._nom_cam_quat = model.cam_quat.copy()
        self._nom_cam_fovy = model.cam_fovy.copy()

        # Per-episode photometric parameters (applied consistently across all frames in an episode)
        self._ep_gain = 1.0
        self._ep_bias = 0.0
        self._ep_gamma = 1.0
        self._ep_blur_k = 0
        self._ep_noise_std = 0.0

    def restore_nominal(self) -> None:
        self.model.mat_rgba[:] = self._nom_mat_rgba
        self.model.geom_rgba[:] = self._nom_geom_rgba
        self.model.tendon_rgba[:] = self._nom_tendon_rgba
        self.model.light_pos[:] = self._nom_light_pos
        self.model.light_dir[:] = self._nom_light_dir
        self.model.light_diffuse[:] = self._nom_light_diffuse
        self.model.light_ambient[:] = self._nom_light_ambient
        self.model.cam_pos[:] = self._nom_cam_pos
        self.model.cam_quat[:] = self._nom_cam_quat
        self.model.cam_fovy[:] = self._nom_cam_fovy
        self._ep_gain = 1.0
        self._ep_bias = 0.0
        self._ep_gamma = 1.0
        self._ep_blur_k = 0
        self._ep_noise_std = 0.0

    def randomize_episode(self, mode: str, rng: np.random.Generator) -> None:
        """Apply visual domain randomization at the start of an episode."""
        if mode not in VALID_VISUAL_DR_MODES:
            raise ValueError(f"Unknown visual DR mode {mode!r}; choose from {VALID_VISUAL_DR_MODES}.")

        self.restore_nominal()
        if mode == "none":
            return

        if mode == "real_matched":
            # White/off-white 3D-printed SO-101 links, dark STS3215 servos, light cup, green/teal ball
            arm_v = float(rng.uniform(0.84, 0.96))
            arm_rgb = np.clip(arm_v + rng.uniform(-0.04, 0.04, size=3), 0.72, 0.99)
            servo_v = float(rng.uniform(0.10, 0.24))
            servo_rgb = np.array([servo_v, servo_v, servo_v + rng.uniform(-0.02, 0.03)])
            cup_v = float(rng.uniform(0.86, 0.98))
            cup_alpha = float(rng.uniform(0.75, 0.98))
            ball_rgb = np.array(
                [rng.uniform(0.05, 0.26), rng.uniform(0.56, 0.92), rng.uniform(0.24, 0.56)]
            )
            floor_tint = rng.uniform(0.68, 0.92, size=3)
            ped_rgb = rng.uniform(0.45, 0.78, size=3)
            pos_jitter = 0.025
            rot_deg = 2.5
            fovy_jitter = 3.0
            self._ep_gain = float(rng.uniform(0.88, 1.12))
            self._ep_bias = float(rng.uniform(-12.0, 12.0))
            self._ep_gamma = float(rng.uniform(0.88, 1.14))
            self._ep_blur_k = 3 if rng.random() < 0.25 else 0
            self._ep_noise_std = float(rng.uniform(1.5, 4.5))
        else:
            # Full sim-to-real visual randomization across realistic hardware/ball palettes
            palette_choice = int(rng.integers(0, 6))
            if palette_choice == 0:  # green / teal (matches real ball)
                ball_rgb = np.array([rng.uniform(0.02, 0.28), rng.uniform(0.50, 0.96), rng.uniform(0.15, 0.60)])
            elif palette_choice == 1:  # orange
                ball_rgb = np.array([rng.uniform(0.85, 1.0), rng.uniform(0.20, 0.55), rng.uniform(0.0, 0.15)])
            elif palette_choice == 2:  # blue
                ball_rgb = np.array([rng.uniform(0.05, 0.25), rng.uniform(0.25, 0.60), rng.uniform(0.75, 1.0)])
            elif palette_choice == 3:  # yellow
                ball_rgb = np.array([rng.uniform(0.82, 1.0), rng.uniform(0.72, 0.98), rng.uniform(0.02, 0.22)])
            elif palette_choice == 4:  # red
                ball_rgb = np.array([rng.uniform(0.78, 1.0), rng.uniform(0.05, 0.22), rng.uniform(0.05, 0.22)])
            else:  # white / bright grey
                wv = float(rng.uniform(0.80, 0.98))
                ball_rgb = np.array([wv, wv, wv])

            arm_rgb = (
                rng.uniform(0.76, 0.97, size=3)
                if rng.random() < 0.65
                else rng.uniform(0.12, 0.45, size=3)
            )
            servo_rgb = (
                rng.uniform(0.08, 0.28, size=3)
                if rng.random() < 0.70
                else np.array([rng.uniform(0.80, 0.98), rng.uniform(0.35, 0.58), rng.uniform(0.04, 0.18)])
            )
            cup_v = float(rng.uniform(0.78, 0.98))
            cup_alpha = float(rng.uniform(0.65, 1.0))
            floor_tint = rng.uniform(0.35, 0.98, size=3)
            ped_rgb = rng.uniform(0.18, 0.85, size=3)
            pos_jitter = 0.045
            rot_deg = 4.0
            fovy_jitter = 5.0
            self._ep_gain = float(rng.uniform(0.80, 1.20))
            self._ep_bias = float(rng.uniform(-20.0, 20.0))
            self._ep_gamma = float(rng.uniform(0.80, 1.25))
            self._ep_blur_k = 3 if rng.random() < 0.40 else 0
            self._ep_noise_std = float(rng.uniform(2.0, 7.0))

        # Apply material colors
        if self._mat_ids["arm_mat"] >= 0:
            self.model.mat_rgba[self._mat_ids["arm_mat"], :3] = arm_rgb
        if self._mat_ids["servo_mat"] >= 0:
            self.model.mat_rgba[self._mat_ids["servo_mat"], :3] = servo_rgb
        if self._mat_ids["cup_mat"] >= 0:
            cup_rgb = np.clip(cup_v + rng.uniform(-0.05, 0.05, size=3), 0.5, 1.0)
            self.model.mat_rgba[self._mat_ids["cup_mat"], :3] = cup_rgb
            self.model.mat_rgba[self._mat_ids["cup_mat"], 3] = cup_alpha
        if self._mat_ids["ball_mat"] >= 0:
            self.model.mat_rgba[self._mat_ids["ball_mat"], :3] = ball_rgb
        if self._mat_ids["grid_mat"] >= 0:
            self.model.mat_rgba[self._mat_ids["grid_mat"], :3] = floor_tint
        if self._pedestal_geom_id >= 0:
            self.model.geom_rgba[self._pedestal_geom_id, :3] = ped_rgb
        if self._tendon_id >= 0:
            sv = float(rng.uniform(0.65, 0.98))
            self.model.tendon_rgba[self._tendon_id, :3] = [sv, sv, sv]

        # Randomize lighting
        if self.model.nlight > 0:
            self.model.light_pos[0] = self._nom_light_pos[0] + rng.uniform(-0.5, 0.5, size=3)
            self.model.light_diffuse[0] = np.clip(
                self._nom_light_diffuse[0] * rng.uniform(0.75, 1.25, size=3), 0.25, 1.0
            )
            self.model.light_ambient[0] = np.clip(
                self._nom_light_ambient[0] * rng.uniform(0.70, 1.35, size=3), 0.10, 0.60
            )

        # Randomize camera pose and field of view
        if self._cam_id >= 0:
            self.model.cam_pos[self._cam_id] = self._nom_cam_pos[self._cam_id] + rng.uniform(
                -pos_jitter, pos_jitter, size=3
            )
            rot_rad = math.radians(rot_deg)
            dq = _euler_xyz_to_quat(
                float(rng.uniform(-rot_rad, rot_rad)),
                float(rng.uniform(-rot_rad, rot_rad)),
                float(rng.uniform(-rot_rad, rot_rad)),
            )
            q_new = _quat_mul(self._nom_cam_quat[self._cam_id], dq)
            self.model.cam_quat[self._cam_id] = q_new / max(1e-8, float(np.linalg.norm(q_new)))
            self.model.cam_fovy[self._cam_id] = float(
                np.clip(
                    self._nom_cam_fovy[self._cam_id] + rng.uniform(-fovy_jitter, fovy_jitter),
                    36.0,
                    64.0,
                )
            )

    def augment_rgb_frame(
        self, frame_rgb: np.ndarray, mode: str, rng: np.random.Generator
    ) -> np.ndarray:
        """Apply realistic camera exposure, gamma, blur, and sensor noise to a rendered RGB frame."""
        if mode == "none":
            return frame_rgb

        img = frame_rgb.astype(np.float32)
        if self._ep_gamma != 1.0:
            img = 255.0 * np.power(np.clip(img / 255.0, 0.0, 1.0), self._ep_gamma)
        img = img * self._ep_gain + self._ep_bias
        if self._ep_noise_std > 0.0:
            img = img + rng.normal(0.0, self._ep_noise_std, size=img.shape).astype(np.float32)
        out = np.clip(img, 0.0, 255.0).astype(np.uint8)
        if self._ep_blur_k >= 3:
            out = cv2.GaussianBlur(out, (self._ep_blur_k, self._ep_blur_k), 0)
        return out


def resolve_checkpoint_path(checkpoint: str | Path) -> str:
    """Resolve a local run/checkpoint path to a directory containing `config.json`, or return HF repo ID."""
    p = Path(checkpoint)
    if not p.exists():
        # Treat non-existent paths as Hugging Face Hub repo IDs (e.g., "user/repo")
        return str(checkpoint)

    if (p / "config.json").is_file():
        return str(p)
    if (p / "pretrained_model" / "config.json").is_file():
        return str(p / "pretrained_model")
    last_pm = p / "checkpoints" / "last" / "pretrained_model"
    if (last_pm / "config.json").is_file():
        return str(last_pm)

    ckpt_dir = p / "checkpoints"
    if ckpt_dir.is_dir():
        candidates = []
        for sub in ckpt_dir.iterdir():
            pm = sub / "pretrained_model"
            if (pm / "config.json").is_file():
                m = re.search(r"(\d+)$", sub.name)
                step_num = int(m.group(1)) if m else -1
                candidates.append((step_num, pm))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return str(candidates[0][1])

    raise FileNotFoundError(
        f"Could not locate a LeRobot policy `config.json` under '{checkpoint}'. "
        "Pass a `pretrained_model/` directory, checkpoint directory, run directory, or HF repo ID."
    )


@dataclass
class LoadedVLAPolicy:
    """Unified inference wrapper for ACT, Diffusion Policy, and SmolVLA checkpoints."""

    policy: Any
    preprocessor: Any
    postprocessor: Any
    config: Any
    policy_type: str
    checkpoint_path: str
    device: str
    image_keys: list[str]
    expected_hw: tuple[int, int] | None
    task_prompt: str = DEFAULT_TASK_PROMPT

    def reset(self) -> None:
        self.policy.reset()
        if hasattr(self.preprocessor, "reset"):
            self.preprocessor.reset()
        if hasattr(self.postprocessor, "reset"):
            self.postprocessor.reset()

    def select_action_deg(
        self,
        state_deg_6: np.ndarray,
        frame_rgb_hwc: np.ndarray,
        task_prompt: str | None = None,
    ) -> np.ndarray:
        """Run one closed-loop inference step and return 6-DOF target joint degrees."""
        import torch

        state_arr = np.asarray(state_deg_6, dtype=np.float32).reshape(-1)
        img_hwc = frame_rgb_hwc
        if self.expected_hw is not None:
            img_hwc = resize_rgb_if_needed(img_hwc, self.expected_hw)

        # HWC uint8 [0, 255] -> CHW float32 [0.0, 1.0] (unbatched; preprocessor adds batch dim)
        img_chw = (
            torch.from_numpy(np.ascontiguousarray(img_hwc))
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            / 255.0
        )
        obs: dict[str, Any] = {
            STATE_KEY: torch.from_numpy(np.ascontiguousarray(state_arr)),
            "task": task_prompt if task_prompt is not None else self.task_prompt,
        }
        # Populate the primary visual key expected by this checkpoint (e.g. observation.images.front
        # or observation.images.camera1 when finetuned from lerobot/smolvla_base).
        if IMAGE_KEY in self.image_keys:
            primary_img_key = IMAGE_KEY
        elif "observation.images.camera1" in self.image_keys:
            primary_img_key = "observation.images.camera1"
        elif self.image_keys:
            primary_img_key = self.image_keys[0]
        else:
            primary_img_key = IMAGE_KEY
        obs[primary_img_key] = img_chw

        batch = self.preprocessor(obs)
        with torch.inference_mode():
            action = self.policy.select_action(batch)
        action = self.postprocessor(action)

        if isinstance(action, torch.Tensor):
            action_np = action.detach().cpu().numpy()
        else:
            action_np = np.asarray(action)
        return action_np.reshape(-1).astype(np.float32)


def load_vla_policy(
    checkpoint: str | Path,
    device: str = "auto",
    temporal_ensemble_coeff: float | None = None,
    n_action_steps: int | None = None,
    num_inference_steps: int | None = None,
    task_prompt: str = DEFAULT_TASK_PROMPT,
) -> LoadedVLAPolicy:
    """Load any trained LeRobot policy (ACT, Diffusion Policy, SmolVLA) with its pre/post processors."""
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    resolved = resolve_checkpoint_path(checkpoint)
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    cfg = PreTrainedConfig.from_pretrained(resolved)
    cfg.device = resolved_device

    # Optional runtime overrides for chunking vs. temporal-ensembling ablation experiments
    if temporal_ensemble_coeff is not None and hasattr(cfg, "temporal_ensemble_coeff"):
        cfg.temporal_ensemble_coeff = float(temporal_ensemble_coeff)
        if hasattr(cfg, "n_action_steps"):
            # ACT requires n_action_steps == 1 whenever temporal ensembling is active
            cfg.n_action_steps = 1
    elif n_action_steps is not None and hasattr(cfg, "n_action_steps"):
        max_steps = getattr(cfg, "chunk_size", getattr(cfg, "horizon", n_action_steps))
        cfg.n_action_steps = int(min(int(n_action_steps), int(max_steps)))

    if num_inference_steps is not None and hasattr(cfg, "num_inference_steps"):
        cfg.num_inference_steps = int(num_inference_steps)

    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(resolved, config=cfg)
    policy.to(resolved_device)
    policy.eval()

    try:
        preprocessor, postprocessor = make_pre_post_processors(
            cfg,
            pretrained_path=resolved,
            preprocessor_overrides={"device_processor": {"device": resolved_device}},
        )
    except Exception:
        preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=resolved)

    # Identify visual feature keys and expected (H, W)
    image_features = getattr(cfg, "image_features", None) or {}
    image_keys = list(image_features.keys())
    expected_hw: tuple[int, int] | None = None
    if image_keys:
        ft = image_features[image_keys[0]]
        shape = tuple(getattr(ft, "shape", ()))
        if len(shape) == 3:
            # PolicyFeature visual shapes in LeRobot are (C, H, W)
            expected_hw = (int(shape[1]), int(shape[2]))

    return LoadedVLAPolicy(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        config=cfg,
        policy_type=str(cfg.type),
        checkpoint_path=resolved,
        device=resolved_device,
        image_keys=image_keys,
        expected_hw=expected_hw,
        task_prompt=task_prompt,
    )
