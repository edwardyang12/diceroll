# SO-101 Cup-and-Ball (Kendama) — 3-Way Robotics Benchmark Design Doc

> **Purpose:** Up-to-date engineering specification and parallel-development reference for benchmarking **Sim-to-Real RL** (`sim_rl/`), **VLA / Imitation Learning** (`vla_il/`), and **LLM-Robotics** (`llm_robotics/`) on the Hugging Face LeRobot **SO-101** 6-DOF arm.
>
> **Status:** `common/` and Track 1 (`sim_rl/`) are implemented and undergoing real-world sim-to-real tuning. Track 2 (`vla_il/`) and Track 3 (`llm_robotics/`) are scaffolded and ready for parallel development.

---

## 1. Hardware Findings, Environment & Validated Constraints

Real-world testing on the SO-101 (Feetech STS3215 serial bus servos) established the following ground-truth constraints:

* **Python Environment & Robot Identity:**
  * **Conda env:** `lerobot` (Windows, Python 3.12, CUDA RTX 4090, 32 CPU threads).
  * **LeRobot import path:** Use `lerobot.robots.so_follower` (`SO101Follower`, `SO101FollowerConfig`) with fallback to `lerobot.robots.so101_follower` (already handled in `common/robot_interface.py`).
  * **Calibrated robot ID:** `my_awesome_follower_arm` (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`). Default serial port on this setup is typically `COM24` (check Device Manager).
  * **CRITICAL LeRobot Safety Caveat:** In `MotorNormMode.DEGREES`, LeRobot's `MotorsBusBase._unnormalize()` does **not** clamp out-of-range degree targets in software. All tracks **must** route motor commands through `common.robot_interface.SO101SafeRobot`, which enforces calibrated `range_min`/`range_max` limits with an `8°` inward safety margin, velocity capping, `hw_max_relative_target_deg = 25.0°`, and `wrist_flex` auto-leveling.
* **Actuator Envelope:**
  * **Speed:** Datasheet no-load max is $\approx 45\text{ RPM}$ ($270^\circ/\text{s}$), but realistic loaded dynamic tracking (under `P_Coefficient = 16` + arm/cup inertia) is capped at **$180^\circ/\text{s}$** (`3.6 deg/step` at $50\text{ Hz}$).
  * **Loop & mechanics:** USB control loop $\approx 50\text{ Hz}$, joint backlash $\approx 0.6^\circ\text{--}1.3^\circ$, payload $\approx 500\text{ g}$, no torque feedback.
  * **Validated Joint Signs (relative to MuJoCo `kendama.xml` & upright front camera):**
    * `shoulder_pan`: **`-1`** (`+deg` on real SO-101 rotates **left** / CW from above in the upright front camera view; `-deg` rotates **right**).
    * `shoulder_lift`, `elbow_flex`: **`+1`** (`+deg` pitches forward/down).
    * `wrist_flex`: auto-levels via `base_wrist - (d_lift + d_elbow)`.
* **Validated Pumping Strategy:**
  * Side-to-side oscillation using `shoulder_pan` (zero gravity load, keeps cup level) at **$f = 0.90\text{ Hz}$** with a **$25\text{ cm}$ string** swings the ball up to cup-rim height (peaking at only $\approx 141^\circ/\text{s}$ for $25^\circ$ amplitude).
* **Physical & Camera Setup:**
  * **Cup-to-Ball Ratio:** Wide lightweight cup ($\sim 8\text{--}9\text{ cm}$ rim) with a $\sim 2.5\text{--}3\text{ cm}$ weighted ball ($\sim 3:1$ ratio).
  * **Table-Edge Clearance:** Mount/position the SO-101 base at the **edge of the table/tray** (or elevated) so the hanging ball clears the surface by $\ge 10\text{ cm}$; otherwise the ball drags on the table during swings.
  * **Base Stability:** Clamp or weight the SO-101 base to prevent yaw drift during high-amplitude `shoulder_pan` swings.
  * **Visual Contrast:** Wrap the ball in bright green/orange/blue tape (current ball uses bright green/teal tape for contrast against the white arm/door and red tray). `common/ball_tracker.py` supports `orange`, `neon_green`, `red`, `blue`, `yellow`, and `white` presets.
  * **Single Front-Facing Camera:** Currently mounted in **front** of the arm (`front_2d` view seeing lateral `Y` + vertical `Z`) and physically **upside-down**, so pass **`--rotate 180`** (non-mirrored upright view: door on left, monitor on right).
  * **Shared Calibration Files (repo root):**
    * `kendama_base_pose.json` (`kendama_home` key) — recorded via `common/record_base_pose.py`. Always use `robot.set_base_pose()` + `robot.move_smooth()` to return cleanly between trials without `wrist_flex` drift.
    * `camera_calib.json` — 3-click plane + FK scale calibration (`cup_u0/v0`, `meters_per_pixel ≈ 1.07 mm/px`, `fk_horiz_scale ≈ 0.62`, `rotate = 180`).
* **Critical Timing Rules (Windows):**
  * Never use `time.sleep()` inside the $50\text{ Hz}$ control loop (Windows timer resolution causes $\sim 15.6\text{ ms}$ jitter). Always use `common.robot_interface.busy_sleep_until()` (`time.perf_counter()`).
  * Never encode video (`cv2.VideoWriter.write()`) or perform disk I/O inside the $50\text{ Hz}$ loop — buffer frames in RAM during the 5–6 s trial and write MP4/keyframes immediately afterward.

---

## 2. Actual Repository Structure

Both direct invocation (`python sim_rl\train_ppo.py ...`) and module invocation (`python -m sim_rl.train_ppo ...`) work across all runnable scripts (each entrypoint prepends repo root to `sys.path`).

```text
d:\Edward\diceroll\
├── docs/
│   └── so_101_cup_and_ball_design_doc.md  # This document
├── kendama_base_pose.json                 # Shared recorded SO-101 starting pose (kendama_home)
├── camera_calib.json                      # Shared 3-click front-camera & FK scale calibration
├── common/                                # [IMPLEMENTED — SHARED CONTRACT]
│   ├── robot_interface.py                 # 50 Hz busy-wait SO101SafeRobot + calibration loader + drift-free move_smooth
│   ├── ball_tracker.py                    # 60 Hz OpenCV HSV tracker w/ shape gating, rotation/flip & EMA velocity
│   └── record_base_pose.py                # Safe torque-off base-pose extractor + calibrated headroom checker
├── sim_rl/                                # [IMPLEMENTED — TRACK 1: SIM-TO-REAL RL]
│   ├── assets/kendama.xml                 # MuJoCo MJCF (elevated SO-101 + 8mm hollow cup + 25cm tendon + ball + arm-ball collision)
│   ├── env_kendama.py                     # Gymnasium env (front_2d/side_2d/full_3d, optional history stack, calibrated guardrails, DR)
│   ├── train_ppo.py                       # SB3 PPO w/ VecNormalize, SPS/ETA, GPU, WandB, timestamped runs & eval MP4s
│   ├── eval_sim.py                        # Open-loop 0.90 Hz pump check + PPO eval w/ failure breakdown & MP4 capture
│   └── deploy_real.py                     # 50 Hz real-robot PPO deployment w/ 3-click FK calib, live HUD & MP4 replay
├── vla_il/                                # [SCAFFOLDED — TRACK 2: VLA / IMITATION LEARNING]
│   ├── record_demos.py                    # 50 Hz demo recorder scaffold
│   └── eval_vla_kendama.py                # ACT / Diffusion Policy / SmolVLA evaluation scaffold
├── llm_robotics/                          # [SCAFFOLDED — TRACK 3: LLM-ROBOTICS]
│   ├── primitives.py                      # Implemented parameterized resonant pump + apex catch primitive
│   └── llm_agent_loop.py                  # VLM visual-miss diagnosis & parameter tuning loop scaffold
└── runs/                                  # Training outputs (ppo_kendama_<unix_ts>/) & real replay videos (real_videos/)
```

---

## 3. Track 1: MuJoCo Sim + Sim-to-Real RL (Implemented)

### Implemented Specification
* **Simulation (`sim_rl/assets/kendama.xml`):**
  * Elevated pedestal (`base_link` at $z = 0.75\text{ m}$) so the hanging ball has $> 60\text{ cm}$ floor clearance (prevents sim floor-bounce exploits).
  * 16-segment watertight hollow flared cup ($8.8\text{ cm}$ rim, $8\text{ mm}$ walls, `solref="0.008 0.95"`), $25\text{ cm}$ tension-only spatial tendon (`range="0 0.25"`), $2.8\text{ cm}$ ($25\text{ g}$) ball.
  * **Arm-ball collision enabled** via collision bitmasks (`cup/floor = 1`, `arm/servos/pedestal = 2`, `ball = 4`): ball collides with all arm links without causing arm self-collision.
  * Loaded STS3215 actuator gains (`kp = 18/22/18/16`, `kv = 1.4/1.6/1.4/1.2`, dynamic torque `1.4–1.8 N·m`) and 3 centered cameras (`side_cam`, `front_cam`, `iso_cam`).
* **Action Space (`sim_rl/env_kendama.py`):**
  * 3D normalized delta joint targets in $[-1, 1]$ for `[shoulder_pan, shoulder_lift, elbow_flex]` at $50\text{ Hz}$, capped at `--max-speed-deg-s 180.0` (`3.6 deg/step`).
  * `wrist_flex` is auto-leveled (`-(lift + elbow)`) with coupled headroom clamping and velocity capping.
  * Joint limits are automatically loaded from `my_awesome_follower_arm.json` (`8°` margin), anchored around `kendama_base_pose.json`, and intersected with task limits (`shoulder_pan ±75°`, `shoulder_lift/elbow_flex ±15°` via `--pitch-limit-deg`).
* **Observation Space:**
  * `--obs-mode front_2d` **(default, 10D):** `[qpos(3), qvel(3), ball_rel_y, ball_rel_z, ball_vy, ball_vz]` — matches a single front-facing webcam.
  * `--obs-mode side_2d` (10D) and `--obs-mode full_3d` (12D) are also supported.
  * Optional `--history-len K` ($K > 1$) drops explicit velocities and stacks $K$ frames of `[qpos(3), prev_action(3), ball_rel(2 or 3)]` (`8K` dims).
* **Reward Shaping:**
  * One-time peak height progress (`+18.0` max) + bounded below-rim swing shaping (`0.08 * norm_height^2`, turns off above rim to prevent overhead helicoptering).
  * Descending apex alignment reward (`+0.40` max near rim).
  * Local-frame in-cup stabilization (`0.20–0.60/step`) + **dominant sparse catch bonus (`+200.0`)** after $> 0.5\text{ s}$ (`25` steps) inside the cup (infinite-horizon discounted hold reward is strictly smaller than `+200.0`, preventing catch-stalling reward hacking).
  * Arm-hit penalty (`-1.5/step`), overhead whipping penalty, and light smoothness regularization.
* **Domain Randomization:** String length ($25 \pm 1.5\text{ cm}$), ball mass ($\pm 20\%$), tendon/air damping, servo PD gains ($\pm 15\%$), USB action delay ($1\text{--}2$ steps), joint backlash ($\pm 0.6^\circ\text{--}1.3^\circ$), per-episode camera calibration bias ($\pm 3\text{ mm}$), and sensor noise.
* **Training & Deployment (`train_ppo.py`, `eval_sim.py`, `deploy_real.py`):**
  * SB3 PPO (`MlpPolicy [256, 256] Tanh`, `VecNormalize`, `--lr 2.5e-4 --lr-schedule linear`, `--gamma 0.995`, `--target-kl 0.02`, `--ent-coef 0.003`, `--batch-size 1024`, `--n-steps 512`, `--n-envs 24`).
  * Each run saves to `runs/ppo_kendama_<unix_time>/` with `run_config.json`, `best/`, `checkpoints/`, `videos/`, TensorBoard, and optional `--wandb` (including uploaded eval MP4s).
  * `eval_sim.py` and `deploy_real.py` auto-load `obs_mode`, `history_len`, `max_speed_deg_s`, and `pitch_limit_deg` from `run_config.json`.
  * `deploy_real.py` runs 3-click auto-pan FK calibration (`fk_horiz_scale`), displays a live magenta FK cup crosshair to verify sign/scale alignment, supports `--dry-run`, and saves RAM-buffered MP4 trial replays to `runs/real_videos/`.

### Current Track 1 Sim Checkpoints
* `full_3d` (12D, $270^\circ/\text{s}$, no arm collision): `100%` eval catch rate (`runs/ppo_kendama_1798704667`).
* `front_2d` (10D, $180^\circ/\text{s}$, $\pm 15^\circ$ pitch, arm-ball collision ON): **`100%` (20/20) nominal / `75%` (15/20) full DR** (`runs/ppo_kendama_1798764549`). Active work: real-world table-edge clearance & sim-to-real transfer.

---

## 4. Track 2: VLA / Imitation Learning (Ready for Parallel Development)

### Design Specification
* **Goal:** Evaluate whether action-chunking imitation policies (LeRobot **ACT**, **Diffusion Policy**, or **SmolVLA**) can learn rhythmic phase-locking and reactive visual catching from demonstrations.
* **Data Collection (`vla_il/record_demos.py`):**
  * Record 30–50 successful episodes (via human leader-arm teleop or distilled from a successful Track 1 real/sim rollout) at $50\text{ Hz}$ into a LeRobot v2/v3 dataset with `observation.state` (6-DOF degrees from `SO101SafeRobot`), `action` (6-DOF target degrees), and `observation.images.front` (front-view RGB camera oriented upright via `rotate=180`).
  * **Timing rule:** Buffer RGB frames + joint states in RAM during each 5–6 s episode and write to disk / LeRobot dataset *between* episodes so disk I/O never stalls the $50\text{ Hz}$ loop.
* **Evaluation (`vla_il/eval_vla_kendama.py`):**
  * Connect via `SO101SafeRobot(port=args.port, robot_id="my_awesome_follower_arm")`.
  * Load `kendama_base_pose.json`, call `robot.set_base_pose(base_pose)` + `robot.move_smooth(base_pose, duration_s=1.2)` before and after every trial.
  * Preprocess upright (`--rotate 180`) front-view RGB frames to the policy's expected `CHW` float32 tensor, run `policy.select_action(batch)` inside `torch.inference_mode()`, send through `robot.send_action(action_dict)` (with `apply_auto_level=False` if the policy outputs all 6 joints directly, or `True` if controlling only `[pan, lift, elbow]`), and sleep via `busy_sleep_until()`.
  * Save RAM-buffered trial MP4 replays to `runs/vla_videos/` for failure-mode review.
* **Key Research Question:** Does action chunking (`chunk_size`) blur the fast apex catch, or does temporal ensembling preserve catch timing?

---

## 5. Track 3: LLM-Robotics / Agent-as-Policy (Ready for Parallel Development)

### Design Specification
* **Goal:** Give a frontier VLM/LLM a fair shot without being crippled by $50\text{ Hz}$ cloud latency.
* **Implemented Motion Primitive (`llm_robotics/primitives.py`):**
  * Already implemented as `KendamaParams` + `execute_primitive(robot, params, hz=50.0)`:
    $$\theta = [\text{freq\_hz},\ \text{amp\_deg},\ \text{cycles},\ \text{catch\_pan\_offset},\ \text{catch\_drop\_deg},\ \text{catch\_duration\_s}]$$
  * Phase 1 runs a $0.5$-cycle smooth ramp-in sinusoidal `shoulder_pan` pump; Phase 2 executes the final `catch_pan_offset` intercept + `catch_drop_deg` damping drop while `SO101SafeRobot` keeps `wrist_flex` level and enforces calibrated limits.
  * **Important update needed when wiring `llm_agent_loop.py`:** Anchor `execute_primitive` to the fixed `kendama_base_pose.json` (`robot.set_base_pose()` + `robot.move_smooth()`) rather than re-reading `record_base_pose()` each iteration so the starting pose never drifts across trials.
* **Closed-Loop VLM Self-Correction (`llm_robotics/llm_agent_loop.py`):**
  1. Capture webcam frames (`--rotate 180`, buffered in RAM during `execute_primitive()` to keep $50\text{ Hz}$ jitter-free) and save a full trial MP4 + a **6–8 frame apex keyframe contact sheet** (e.g., around the final `0.8 s` of pumping through the catch maneuver).
  2. Pass the keyframe strip + parameter/outcome history (including explicit sign convention: `+shoulder_pan` / `+catch_pan_offset` moves **left** in the upright front camera, `-` moves **right**; `+catch_drop_deg` drops the cup) to the VLM API (e.g., Gemini / Claude / OpenAI).
  3. Parse strict JSON output clamped to safe parameter bounds (e.g., `freq_hz ∈ [0.70, 1.15]`, `amp_deg ∈ [10, 50]`, `cycles ∈ [1.5, 5.0]`, `catch_pan_offset ∈ [-30, 30]`, `catch_drop_deg ∈ [-12, 15]`) and execute the next iteration (up to $N = 15$ iterations).

---

## 6. Parallel Development Contract & Evaluation Protocol

### File Ownership for Parallel Work
To avoid merge conflicts while developing Track 2 and Track 3 in parallel with Track 1 sim-to-real:
* **Shared read-mostly contract:** `common/robot_interface.py`, `common/ball_tracker.py`, `kendama_base_pose.json`, `camera_calib.json`. Coordinate before changing public method signatures in `common/`.
* **Track 1 (active sim-to-real):** `sim_rl/`
* **Track 2 (VLA / IL):** `vla_il/`
* **Track 3 (LLM-Robotics):** `llm_robotics/`

### Evaluation Protocol (All 3 Tracks)

| Metric | Definition |
| :--- | :--- |
| **Catch Success Rate** | Clean catches out of 20 consecutive real-world trials (ball stays in cup $> 1\text{ s}$). |
| **Adaptation / Compute Cost** | Training GPU/CPU minutes (RL), demo count (VLA), or real-world trials to first catch (LLM). |
| **Failure Mode Breakdown** | `short_of_rim` vs. `rim_bounce` vs. `mistimed_intercept`. |
