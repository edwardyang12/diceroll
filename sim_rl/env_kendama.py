"""Gymnasium environment for SO-101 Cup-and-Ball (Kendama) Sim-to-Real RL."""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import gymnasium as gym
import mujoco
import numpy as np

from common.robot_interface import (
    ACTIVE_KENDAMA_JOINTS,
    DEFAULT_ROBOT_ID,
    compute_relative_joint_limits_deg,
    load_calibrated_joint_limits_deg,
    load_pose_deg,
)

DEFAULT_XML_PATH = Path(__file__).resolve().parent / "assets" / "kendama.xml"
OBS_MODES = ("front_2d", "side_2d", "full_3d")
ARM_GEOM_NAMES = (
    "table_pedestal",
    "base_housing",
    "pan_servo",
    "upper_arm_link",
    "elbow_servo",
    "forearm_link",
    "wrist_servo",
    "wrist_mount",
)


def _segment_segment_dist(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Exact 3D Euclidean distance between closed line segments [p1, q1] and [p2, q2]."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))

    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= 1e-12:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denom)) if denom > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))

    diff = (p1 + d1 * s) - (p2 + d2 * t)
    return float(math.sqrt(float(np.dot(diff, diff))))


class SO101KendamaEnv(gym.Env):
    """SO-101 Cup-and-Ball (Kendama) MuJoCo Gymnasium environment.

    - Action space (3D, [-1, 1]): velocity-capped delta joint targets for
      [shoulder_pan, shoulder_lift, elbow_flex] at 50 Hz. `wrist_flex` is
      automatically leveled to keep the cup upright.
    - Observation space (controlled by `obs_mode` and `history_len`):
      * When `history_len == 1` (default): includes explicit velocities:
        - `front_2d` (10D): [qpos(3), qvel(3), ball_rel_y, ball_rel_z, ball_vy, ball_vz]
        - `side_2d`  (10D): [qpos(3), qvel(3), ball_rel_x, ball_rel_z, ball_vx, ball_vz]
        - `full_3d`  (12D): [qpos(3), qvel(3), ball_rel_pos(3), ball_vel(3)]
      * When `history_len > 1` (e.g. `6`, conventional Sim-to-Real position history):
        drops noisy finite-difference velocities and stacks the last `history_len`
        frames [qpos(3), prev_action(3), ball_rel(2 or 3)] -> (8 * K)D or (9 * K)D.
    - Domain randomization: string length, ball mass, air/string damping,
      servo PD gains, 1-2 step action delay, joint backlash (+/- 0.6-1.3 deg),
      and sensor observation noise.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_XML_PATH,
        control_hz: int = 50,
        max_episode_seconds: float = 5.0,
        domain_rand: bool = True,
        obs_mode: str = "front_2d",
        history_len: int = 1,
        max_speed_deg_s: float = 180.0,
        pitch_limit_deg: float = 18.0,
        render_mode: str | None = None,
        camera_name: str = "iso_cam",
        robot_id: str | None = DEFAULT_ROBOT_ID,
        calibration_path: str | Path | None = None,
        base_pose_deg: dict[str, float] | None = None,
        base_pose_path: str | Path | None = None,
        base_pose_key: str | None = None,
        safety_margin_deg: float = 8.0,
    ) -> None:
        super().__init__()
        if obs_mode not in OBS_MODES:
            raise ValueError(f"Unknown obs_mode '{obs_mode}'. Choose from {OBS_MODES}.")
        if history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {history_len}.")

        self.xml_path = str(xml_path)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        self.control_hz = control_hz
        self.control_dt = 1.0 / control_hz
        self.n_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))
        self.max_steps = int(round(max_episode_seconds * control_hz))
        self.domain_rand = domain_rand
        self.obs_mode = obs_mode
        self.history_len = int(history_len)
        self.max_speed_deg_s = float(max_speed_deg_s)
        self.pitch_limit_deg = float(pitch_limit_deg)
        self.render_mode = render_mode
        self.camera_name = camera_name
        self.robot_id = robot_id
        self.safety_margin_deg = safety_margin_deg

        # Active joints: [shoulder_pan, shoulder_lift, elbow_flex]
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        if self.history_len > 1:
            frame_dim = 9 if obs_mode == "full_3d" else 8
            obs_dim = frame_dim * self.history_len
        else:
            obs_dim = 12 if obs_mode == "full_3d" else 10
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Realistic loaded STS3215 speed cap (default 180 deg/s vs 270 deg/s no-load ceiling)
        self.max_step_deg = self.max_speed_deg_s * self.control_dt
        self.max_step_rad = math.radians(self.max_step_deg)

        # Cache MuJoCo IDs
        self._active_jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ACTIVE_KENDAMA_JOINTS
        ]
        self._wrist_jnt_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex"
        )
        self._wrist_qpos_adr = int(self.model.jnt_qposadr[self._wrist_jnt_id])
        self._qpos_idx = np.array([self.model.jnt_qposadr[j] for j in self._active_jnt_ids])
        self._qvel_idx = np.array([self.model.jnt_dofadr[j] for j in self._active_jnt_ids])

        # Load LeRobot calibration guardrails and intersect with base pose + MuJoCo XML limits
        if base_pose_deg is None and base_pose_path is not None:
            base_pose_deg = load_pose_deg(base_pose_path, pose_key=base_pose_key)
        self.base_pose_deg = dict(base_pose_deg) if base_pose_deg is not None else {}

        self.calibrated_limits_deg, self.calibration_file = load_calibrated_joint_limits_deg(
            robot_id=robot_id or DEFAULT_ROBOT_ID,
            margin_deg=safety_margin_deg,
            calibration_path=calibration_path,
            strict=False,
        )
        task_excursion_deg = {
            "shoulder_pan": (-55.0, 55.0),
            "shoulder_lift": (-self.pitch_limit_deg, self.pitch_limit_deg),
            "elbow_flex": (-self.pitch_limit_deg, self.pitch_limit_deg),
            "wrist_flex": (-85.0, 85.0),
        }
        rel_limits_deg = compute_relative_joint_limits_deg(
            self.calibrated_limits_deg,
            base_pose_deg=self.base_pose_deg,
            task_excursion_deg=task_excursion_deg,
        )

        xml_low = np.array([self.model.jnt_range[j, 0] for j in self._active_jnt_ids], dtype=np.float64)
        xml_high = np.array([self.model.jnt_range[j, 1] for j in self._active_jnt_ids], dtype=np.float64)
        cal_low = np.deg2rad([rel_limits_deg[j][0] for j in ACTIVE_KENDAMA_JOINTS])
        cal_high = np.deg2rad([rel_limits_deg[j][1] for j in ACTIVE_KENDAMA_JOINTS])

        self.joint_low = np.maximum(xml_low, cal_low)
        self.joint_high = np.minimum(xml_high, cal_high)
        if np.any(self.joint_low > self.joint_high):
            raise ValueError(
                f"Calibrated relative joint limits {rel_limits_deg} do not overlap with MuJoCo limits."
            )

        wrist_xml_lo, wrist_xml_hi = self.model.jnt_range[self._wrist_jnt_id]
        wrist_cal_lo, wrist_cal_hi = np.deg2rad(rel_limits_deg["wrist_flex"])
        self.wrist_low = float(max(wrist_xml_lo, wrist_cal_lo))
        self.wrist_high = float(min(wrist_xml_hi, wrist_cal_hi))

        # Mirror calibrated limits into MuJoCo actuator control ranges as an extra guardrail
        for i, jid in enumerate(self._active_jnt_ids):
            self.model.actuator_ctrlrange[i, 0] = max(
                float(self.model.actuator_ctrlrange[i, 0]), float(self.joint_low[i])
            )
            self.model.actuator_ctrlrange[i, 1] = min(
                float(self.model.actuator_ctrlrange[i, 1]), float(self.joint_high[i])
            )
            self.model.jnt_range[jid, 0] = max(float(self.model.jnt_range[jid, 0]), float(self.joint_low[i]))
            self.model.jnt_range[jid, 1] = min(float(self.model.jnt_range[jid, 1]), float(self.joint_high[i]))
        self.model.actuator_ctrlrange[3, 0] = max(float(self.model.actuator_ctrlrange[3, 0]), self.wrist_low)
        self.model.actuator_ctrlrange[3, 1] = min(float(self.model.actuator_ctrlrange[3, 1]), self.wrist_high)

        self.active_limits_deg: dict[str, tuple[float, float]] = {
            j: (float(np.rad2deg(self.joint_low[i])), float(np.rad2deg(self.joint_high[i])))
            for i, j in enumerate(ACTIVE_KENDAMA_JOINTS)
        }
        self.active_limits_deg["wrist_flex"] = (
            float(np.rad2deg(self.wrist_low)),
            float(np.rad2deg(self.wrist_high)),
        )

        self._ball_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        self._ball_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self._arm_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in ARM_GEOM_NAMES
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) >= 0
        }
        self._ball_jnt_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_freejoint"
        )
        self._ball_qpos_adr = int(self.model.jnt_qposadr[self._ball_jnt_id])
        self._ball_qvel_adr = int(self.model.jnt_dofadr[self._ball_jnt_id])

        self._cup_center_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "cup_center"
        )
        self._cup_rim_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "cup_rim_center"
        )
        self._anchor_cup_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "string_anchor_cup"
        )
        self._tendon_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_TENDON, "kendama_string"
        )
        self._base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._upper_arm_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "upper_arm")
        self._forearm_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "forearm")
        self._wrist_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_body")

        # Store nominal physical parameters for domain randomization
        self._nom_string_len = float(self.model.tendon_range[self._tendon_id, 1])
        self._nom_ball_mass = float(self.model.body_mass[self._ball_body_id])
        self._nom_ball_inertia = self.model.body_inertia[self._ball_body_id].copy()
        self._nom_tendon_damping = float(self.model.tendon_damping[self._tendon_id])
        self._nom_gainprm = self.model.actuator_gainprm.copy()
        self._nom_biasprm = self.model.actuator_biasprm.copy()
        self._nom_ball_damping = self.model.dof_damping[
            self._ball_qvel_adr : self._ball_qvel_adr + 6
        ].copy()

        # Catch detection parameters (> 0.5 s settled inside cup local cylinder)
        self._catch_hold_steps = int(round(0.5 * control_hz))
        self._cup_inner_radius = 0.037
        self._cup_z_min = -0.034
        self._cup_z_max = 0.030

        # Episode state
        self.steps = 0
        self._catch_steps = 0
        self._cmd_targets = np.zeros(3, dtype=np.float64)
        self._prev_action = np.zeros(3, dtype=np.float32)
        self._action_queue: deque[np.ndarray] = deque()
        self._obs_history: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._last_ball_rel_meas = np.zeros(3, dtype=np.float64)
        self._cam_calib_bias = np.zeros(3, dtype=np.float64)
        self._cam_fps = float(control_hz)
        self._cam_phase = 0.0
        self._delay_steps = 0
        self._backlash_half_rad = np.zeros(3, dtype=np.float64)
        self._effective_ctrl = np.zeros(3, dtype=np.float64)
        self._wrist_ctrl = 0.0

        # Episode diagnostics (for failure-mode breakdown)
        self._max_ball_rel_rim_z = -1.0
        self._touched_cup = False
        self._arm_hits = 0
        self._tangled = False
        self._min_apex_horiz_dist = np.inf
        self._prev_height_potential = 0.0

        # Renderers (lazily initialized)
        self._viewer = None
        self._renderer = None

    def _apply_domain_randomization(self) -> None:
        """Randomize string length, ball mass, damping, servo gains, latency, and backlash."""
        # Reset nominal model parameters first
        self.model.tendon_range[self._tendon_id, 1] = self._nom_string_len
        self.model.body_mass[self._ball_body_id] = self._nom_ball_mass
        self.model.body_inertia[self._ball_body_id] = self._nom_ball_inertia
        self.model.tendon_damping[self._tendon_id] = self._nom_tendon_damping
        self.model.actuator_gainprm[:] = self._nom_gainprm
        self.model.actuator_biasprm[:] = self._nom_biasprm
        self.model.dof_damping[
            self._ball_qvel_adr : self._ball_qvel_adr + 6
        ] = self._nom_ball_damping

        self._delay_steps = 0
        self._backlash_half_rad[:] = 0.0
        self._cam_calib_bias[:] = 0.0
        self._cam_fps = float(self.control_hz)
        self._cam_phase = 0.0

        if not self.domain_rand:
            return

        rng = self.np_random

        # 1. String length: nominal (27.7 cm -> 32 cm cup-to-ball) +/- 2.0 cm
        string_len = float(self._nom_string_len + rng.uniform(-0.020, 0.020))
        self.model.tendon_range[self._tendon_id, 1] = string_len

        # 2. Ball mass: 15 g +/- 20-25% (scale inertia proportionally for a solid sphere)
        mass_scale = float(rng.uniform(0.80, 1.25))
        self.model.body_mass[self._ball_body_id] = self._nom_ball_mass * mass_scale
        self.model.body_inertia[self._ball_body_id] = self._nom_ball_inertia * mass_scale

        # 3. Air / string damping (wider air drag range for lighter 15 g bouncy ball)
        self.model.tendon_damping[self._tendon_id] = float(rng.uniform(0.0001, 0.0025))
        air_damp = float(rng.uniform(0.0002, 0.0040))
        self.model.dof_damping[self._ball_qvel_adr : self._ball_qvel_adr + 3] = air_damp

        # 4. Servo PD stiffness/damping variation (+/- 20% to cover loaded STS3215 lag)
        kp_scale = rng.uniform(0.80, 1.20, size=self.model.nu)
        kv_scale = rng.uniform(0.80, 1.20, size=self.model.nu)
        self.model.actuator_gainprm[:, 0] = self._nom_gainprm[:, 0] * kp_scale
        self.model.actuator_biasprm[:, 1] = self._nom_biasprm[:, 1] * kp_scale
        self.model.actuator_biasprm[:, 2] = self._nom_biasprm[:, 2] * kv_scale

        # 5. USB serial action latency: 1-2 steps @ 50 Hz (20-40 ms)
        self._delay_steps = int(rng.integers(1, 3))

        # 6. STS3215 gear backlash: +/- 0.6 to 1.3 deg per joint
        backlash_deg = rng.uniform(0.6, 1.3, size=3)
        self._backlash_half_rad = np.deg2rad(backlash_deg)

        # 7. Constant per-episode camera calibration offset (+/- 3 mm) + periodic webcam FPS (26-35 Hz)
        self._cam_calib_bias = rng.uniform(-0.003, 0.003, size=3)
        self._cam_fps = float(rng.uniform(26.0, 35.0))
        self._cam_phase = float(rng.uniform(0.0, 1.0))

    def _apply_backlash(self, target_rad: np.ndarray) -> np.ndarray:
        """Deadzone hysteresis model for gear backlash on each active joint."""
        if not np.any(self._backlash_half_rad > 0.0):
            self._effective_ctrl = target_rad.copy()
            return self._effective_ctrl

        diff = target_rad - self._effective_ctrl
        over = np.abs(diff) > self._backlash_half_rad
        self._effective_ctrl = np.where(
            over,
            target_rad - np.sign(diff) * self._backlash_half_rad,
            self._effective_ctrl,
        )
        return self._effective_ctrl

    def _get_true_kinematics(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cup_center = self.data.site_xpos[self._cup_center_site_id].copy()
        cup_rim = self.data.site_xpos[self._cup_rim_site_id].copy()
        ball_pos = self.data.xpos[self._ball_body_id].copy()
        ball_vel = self.data.qvel[self._ball_qvel_adr : self._ball_qvel_adr + 3].copy()
        return cup_center, cup_rim, ball_pos, ball_vel

    def _get_position_frame(self) -> np.ndarray:
        """Single frame [qpos(3), prev_action(3), ball_rel(2 or 3)] for history stacking."""
        qpos = self.data.qpos[self._qpos_idx].copy()
        cup_center, _, ball_pos, _ = self._get_true_kinematics()
        ball_rel = ball_pos - cup_center

        if self.domain_rand:
            rng = self.np_random
            qpos += rng.normal(0.0, 0.003, size=3)       # ~0.17 deg encoder noise
            # Periodic camera clock (~26-35 FPS inside 50 Hz loop) + 3% occasional missed frame:
            # realistic 1-step holds without freezing all 4 stacked history frames at once.
            new_cam_frame = True
            if self.steps > 0:
                self._cam_phase += self._cam_fps / float(self.control_hz)
                if self._cam_phase >= 1.0:
                    self._cam_phase -= 1.0
                    new_cam_frame = rng.random() >= 0.03
                else:
                    new_cam_frame = False
            if not new_cam_frame:
                ball_rel = self._last_ball_rel_meas.copy()
            else:
                # Realistic ~2.0 mm HSV centroid jitter + per-episode calibration bias
                ball_rel = ball_rel + self._cam_calib_bias + rng.normal(0.0, 0.0020, size=3)

        self._last_ball_rel_meas = ball_rel.copy()
        prev_act = self._prev_action.astype(np.float64)
        if self.obs_mode == "front_2d":
            frame = np.concatenate([qpos, prev_act, ball_rel[[1, 2]]])
        elif self.obs_mode == "side_2d":
            frame = np.concatenate([qpos, prev_act, ball_rel[[0, 2]]])
        else:
            frame = np.concatenate([qpos, prev_act, ball_rel])
        return frame.astype(np.float32)

    def _get_obs(self, reset_history: bool = False) -> np.ndarray:
        if self.history_len > 1:
            frame = self._get_position_frame()
            if reset_history or len(self._obs_history) == 0:
                self._obs_history.clear()
                for _ in range(self.history_len):
                    self._obs_history.append(frame.copy())
            else:
                self._obs_history.append(frame)
            return np.concatenate(list(self._obs_history)).astype(np.float32)

        qpos = self.data.qpos[self._qpos_idx].copy()
        qvel = self.data.qvel[self._qvel_idx].copy()
        cup_center, _, ball_pos, ball_vel = self._get_true_kinematics()
        ball_rel = ball_pos - cup_center

        if self.domain_rand:
            rng = self.np_random
            qpos += rng.normal(0.0, 0.005, size=3)       # ~0.3 deg encoder noise
            qvel += rng.normal(0.0, 0.03, size=3)
            ball_rel += rng.normal(0.0, 0.005, size=3)   # ~5 mm OpenCV tracker jitter
            ball_vel += rng.normal(0.0, 0.07, size=3)

        if self.obs_mode == "front_2d":
            # Single front-facing camera: lateral Y + vertical Z
            obs = np.concatenate([qpos, qvel, ball_rel[[1, 2]], ball_vel[[1, 2]]])
        elif self.obs_mode == "side_2d":
            # Single side-facing camera: radial X + vertical Z
            obs = np.concatenate([qpos, qvel, ball_rel[[0, 2]], ball_vel[[0, 2]]])
        else:
            obs = np.concatenate([qpos, qvel, ball_rel, ball_vel])
        return obs.astype(np.float32)

    def _has_ball_arm_contact(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == self._ball_geom_id and c.geom2 in self._arm_geom_ids) or (
                c.geom2 == self._ball_geom_id and c.geom1 in self._arm_geom_ids
            ):
                return True
        return False

    def _string_arm_clearance(self) -> tuple[float, bool]:
        """Minimum 3D clearance (m) between string segment (anchor->ball) and arm links.

        MuJoCo spatial tendons do not collide with arm geoms, so checking explicit
        segment-to-segment clearance prevents sim policies from ghosting the string
        through the forearm, upper arm, or pedestal.
        """
        anchor = self.data.site_xpos[self._anchor_cup_site_id]
        ball = self.data.xpos[self._ball_body_id]
        p_base = self.data.xpos[self._base_body_id]
        p_ped_bot = np.array([p_base[0], p_base[1], p_base[2] - 0.35], dtype=np.float64)
        p_up = self.data.xpos[self._upper_arm_body_id]
        p_fo = self.data.xpos[self._forearm_body_id]
        p_wr = self.data.xpos[self._wrist_body_id]

        c_forearm = _segment_segment_dist(anchor, ball, p_fo, p_wr) - 0.028
        c_upper = _segment_segment_dist(anchor, ball, p_up, p_fo) - 0.028
        c_ped = _segment_segment_dist(anchor, ball, p_ped_bot, p_up) - 0.052
        min_clear = min(c_forearm, c_upper, c_ped)
        return min_clear, (min_clear <= 0.0)

    def _is_ball_in_cup(
        self, cup_center: np.ndarray, ball_pos: np.ndarray, ball_vel: np.ndarray
    ) -> tuple[bool, float, float, float]:
        # Evaluate containment in the cup's own local frame (handles slight tilt cleanly)
        cup_rot = self.data.site_xmat[self._cup_center_site_id].reshape(3, 3)
        rel_local = cup_rot.T @ (ball_pos - cup_center)
        horiz_dist = float(math.hypot(rel_local[0], rel_local[1]))
        rel_z = float(rel_local[2])

        # Exact world-frame linear velocity of cup_center site
        site_vel_6d = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_SITE,
            self._cup_center_site_id,
            site_vel_6d,
            0,
        )
        cup_vel = site_vel_6d[3:6]
        rel_speed = float(np.linalg.norm(ball_vel - cup_vel))
        in_cup = (
            horiz_dist < self._cup_inner_radius
            and self._cup_z_min <= rel_z <= self._cup_z_max
            and rel_speed < 1.0
        )
        return in_cup, horiz_dist, rel_z, rel_speed

    def _compute_reward(self, action: np.ndarray) -> tuple[float, bool, dict[str, Any]]:
        cup_center, cup_rim, ball_pos, ball_vel = self._get_true_kinematics()
        in_cup, horiz_dist, rel_center_z, rel_speed = self._is_ball_in_cup(
            cup_center, ball_pos, ball_vel
        )

        rel_rim_z = float(ball_pos[2] - cup_rim[2])
        string_len = float(self.model.tendon_range[self._tendon_id, 1])
        ball_speed = float(np.linalg.norm(ball_vel))

        # Track diagnostics for evaluation failure-mode breakdown
        if rel_rim_z > self._max_ball_rel_rim_z:
            self._max_ball_rel_rim_z = rel_rim_z
        if rel_rim_z > -0.02 and ball_vel[2] < 0.35:
            self._min_apex_horiz_dist = min(self._min_apex_horiz_dist, horiz_dist)
        if horiz_dist < 0.055 and abs(rel_center_z) < 0.055:
            self._touched_cup = True

        # 1. Swing-up shaping: strong one-time peak height progress (+18.0 from rest to rim+6cm)
        #    plus gentle bounded swing energy strictly below rim (turns off above rim so
        #    helicoptering overhead cannot farm reward).
        norm_height = float(
            np.clip((rel_rim_z + string_len + 0.08) / (string_len + 0.14), 0.0, 1.0)
        )
        height_progress = 18.0 * max(0.0, norm_height - self._prev_height_potential)
        self._prev_height_potential = max(self._prev_height_potential, norm_height)
        swing_shaping = 0.08 * (norm_height**2) if (not in_cup and rel_rim_z < 0.02) else 0.0

        # 2. Descending apex-intercept shaping (only active near/just above rim while descending)
        apex_reward = 0.0
        if not in_cup and -0.03 <= rel_rim_z <= 0.12 and ball_vel[2] < 0.25:
            horiz_align = math.exp(-(horiz_dist**2) / (2.0 * (0.055**2)))
            vert_align = math.exp(-((rel_rim_z - 0.02) ** 2) / (2.0 * (0.055**2)))
            apex_reward = 0.40 * horiz_align * (0.4 + 0.6 * vert_align)

        # 3. In-cup stabilization & dominant terminal catch bonus (> 0.5 s settled in cup).
        #    Max per-step in-cup reward (0.6) has infinite-horizon discounted sum 60.0 << 200.0,
        #    making stalling/jiggling strictly worse than settling cleanly to trigger catch.
        catch_hold_reward = 0.0
        caught = False
        if in_cup:
            self._catch_steps += 1
            catch_hold_reward = 0.20 + 0.40 * math.exp(-3.0 * rel_speed)
            if self._catch_steps >= self._catch_hold_steps:
                caught = True
                catch_hold_reward += 200.0
        else:
            self._catch_steps = 0

        # 4. Prevent arm/pedestal collisions, string-arm tangles, and overhead helicoptering.
        #    Smooth repulsive buffer within 2.5 cm of tangle, plus hard termination on contact/wrap
        #    so PPO cannot ghost the string through the forearm to collect +200.
        arm_contact = self._has_ball_arm_contact()
        str_clearance, string_tangled = self._string_arm_clearance()
        arm_hit_penalty = 0.0
        tangled = False
        if not in_cup and self.steps > 2:
            if arm_contact or string_tangled:
                self._arm_hits += 1
                self._tangled = True
                tangled = True
                arm_hit_penalty = -12.0
            elif str_clearance < 0.025:
                arm_hit_penalty = -0.30 * (0.025 - str_clearance) / 0.025

        whip_penalty = 0.0
        if rel_rim_z > 0.14:
            whip_penalty -= 0.15 * (rel_rim_z - 0.14) * 10.0
        if ball_speed > 2.4:
            whip_penalty -= 0.05 * (ball_speed - 2.4) ** 2

        # 5. Single-camera planar discipline: in front_2d the policy cannot observe ball_rel_x
        #    (depth), so penalize aggressive lift/elbow whipping and unobservable X-depth drift
        #    so the ball stays centered in the observable Y-Z plane instead of missing fore/aft.
        in_plane_penalty = 0.0
        if self.obs_mode == "front_2d":
            rel_x = abs(float(ball_pos[0] - cup_center[0]))
            in_plane_penalty = -0.012 * float(action[1] ** 2 + action[2] ** 2)
            if not in_cup:
                in_plane_penalty -= 0.03 * max(0.0, rel_x - 0.015)
        elif self.obs_mode == "side_2d":
            rel_y = abs(float(ball_pos[1] - cup_center[1]))
            in_plane_penalty = -0.012 * float(action[0] ** 2)
            if not in_cup:
                in_plane_penalty -= 0.03 * max(0.0, rel_y - 0.015)

        # 6. Light smoothness & servo-friendly regularization (small enough that
        #    even early exploration beats standing still; resonant pumping strongly dominates).
        action_delta = action - self._prev_action
        smooth_penalty = -0.0015 * float(np.dot(action_delta, action_delta))
        action_mag_penalty = -0.0005 * float(np.dot(action, action))

        # Penalize hugging joint limits
        qpos = self.data.qpos[self._qpos_idx]
        limit_margin = np.minimum(qpos - self.joint_low, self.joint_high - qpos)
        limit_penalty = -0.15 * float(np.sum(np.maximum(0.0, 0.08 - limit_margin)))

        reward = (
            height_progress
            + swing_shaping
            + apex_reward
            + catch_hold_reward
            + arm_hit_penalty
            + whip_penalty
            + in_plane_penalty
            + smooth_penalty
            + action_mag_penalty
            + limit_penalty
        )

        info = {
            "caught": caught,
            "tangled": tangled,
            "in_cup": in_cup,
            "catch_steps": self._catch_steps,
            "ball_rel_rim_z": rel_rim_z,
            "max_ball_rel_rim_z": self._max_ball_rel_rim_z,
            "horiz_dist": horiz_dist,
            "min_apex_horiz_dist": self._min_apex_horiz_dist,
            "touched_cup": self._touched_cup,
            "arm_hits": self._arm_hits,
            "string_clearance_m": str_clearance,
        }
        return float(reward), caught, tangled, info

    def _classify_failure(self, caught: bool) -> str:
        if caught:
            return "catch"
        if self._tangled:
            return "arm_tangle"
        if self._max_ball_rel_rim_z < -0.01:
            return "short_of_rim"
        if self._touched_cup:
            return "rim_bounce"
        return "mistimed_intercept"

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._apply_domain_randomization()

        # Optional small initial joint pose jitter (clamped inside calibrated safe bounds)
        init_q = np.clip(np.zeros(3, dtype=np.float64), self.joint_low, self.joint_high)
        if self.domain_rand:
            init_q = np.clip(
                init_q + self.np_random.uniform(-0.04, 0.04, size=3),
                self.joint_low,
                self.joint_high,
            )
        init_wrist = float(np.clip(-(init_q[1] + init_q[2]), self.wrist_low, self.wrist_high))

        self.data.qpos[self._qpos_idx] = init_q
        self.data.qpos[self._wrist_qpos_adr] = init_wrist
        self.data.ctrl[:3] = init_q
        self.data.ctrl[3] = init_wrist
        mujoco.mj_forward(self.model, self.data)

        # Hang ball cleanly below the cup anchor at the randomized string length
        anchor = self.data.site_xpos[self._anchor_cup_site_id].copy()
        string_len = float(self.model.tendon_range[self._tendon_id, 1])
        ball_pos = anchor + np.array([0.0, 0.0, -string_len], dtype=np.float64)
        if self.domain_rand:
            ball_pos[0] += float(self.np_random.uniform(-0.012, 0.012))
            ball_pos[1] += float(self.np_random.uniform(-0.012, 0.012))
            ball_pos[2] = anchor[2] - math.sqrt(
                max(1e-4, string_len**2 - (ball_pos[0] - anchor[0]) ** 2 - (ball_pos[1] - anchor[1]) ** 2)
            )

        self.data.qpos[self._ball_qpos_adr : self._ball_qpos_adr + 3] = ball_pos
        self.data.qpos[self._ball_qpos_adr + 3 : self._ball_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self._catch_steps = 0
        self._cmd_targets = init_q.copy()
        self._effective_ctrl = init_q.copy()
        self._wrist_ctrl = init_wrist
        self._prev_action = np.zeros(3, dtype=np.float32)

        self._action_queue = deque(maxlen=max(1, self._delay_steps + 1))
        for _ in range(self._delay_steps):
            self._action_queue.append(init_q.copy())

        self._max_ball_rel_rim_z = -1.0
        self._touched_cup = False
        self._arm_hits = 0
        self._tangled = False
        self._min_apex_horiz_dist = np.inf
        self._prev_height_potential = 0.0

        return self._get_obs(reset_history=True), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Map normalized action [-1, 1] -> velocity-capped joint targets inside calibrated limits
        next_targets = np.clip(
            self._cmd_targets + act.astype(np.float64) * self.max_step_rad,
            self.joint_low,
            self.joint_high,
        )
        # Keep coupled auto-leveled wrist_flex within its calibrated headroom
        pitch_sum = next_targets[1] + next_targets[2]
        min_pitch_sum = -self.wrist_high
        max_pitch_sum = -self.wrist_low
        if pitch_sum < min_pitch_sum or pitch_sum > max_pitch_sum:
            clamped_sum = float(np.clip(pitch_sum, min_pitch_sum, max_pitch_sum))
            excess = pitch_sum - clamped_sum
            next_targets[1] = float(
                np.clip(next_targets[1] - 0.5 * excess, self.joint_low[1], self.joint_high[1])
            )
            next_targets[2] = float(
                np.clip(clamped_sum - next_targets[1], self.joint_low[2], self.joint_high[2])
            )
        self._cmd_targets = next_targets

        # Apply USB serial latency queue
        self._action_queue.append(self._cmd_targets.copy())
        delayed_target = self._action_queue.popleft()

        # Apply STS3215 gear backlash + velocity-capped auto-leveling wrist
        ctrl_3 = self._apply_backlash(delayed_target)
        desired_wrist = float(np.clip(-(ctrl_3[1] + ctrl_3[2]), self.wrist_low, self.wrist_high))
        wrist_delta = float(np.clip(desired_wrist - self._wrist_ctrl, -self.max_step_rad, self.max_step_rad))
        self._wrist_ctrl = float(np.clip(self._wrist_ctrl + wrist_delta, self.wrist_low, self.wrist_high))

        self.data.ctrl[0] = ctrl_3[0]
        self.data.ctrl[1] = ctrl_3[1]
        self.data.ctrl[2] = ctrl_3[2]
        self.data.ctrl[3] = self._wrist_ctrl

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        reward, caught, tangled, info = self._compute_reward(act)
        self._prev_action = act.copy()
        obs = self._get_obs()

        terminated = caught or tangled
        truncated = self.steps >= self.max_steps
        if terminated or truncated:
            info["outcome"] = self._classify_failure(caught)
            info["is_success"] = caught

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera=self.camera_name)
            return self._renderer.render()

        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer as mj_viewer

                self._viewer = mj_viewer.launch_passive(self.model, self.data)
            if self._viewer.is_running():
                self._viewer.sync()
        return None

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
