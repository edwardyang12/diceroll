# SO-101 Cup-and-Ball (Kendama) — 3-Way Robotics Benchmark

Engineering codebase for benchmarking **Sim-to-Real RL**, **VLA / Imitation Learning**, and **LLM-Robotics** on the Hugging Face LeRobot **SO-101** 6-DOF arm.

## Repository Structure

```text
.
├── common/
│   ├── robot_interface.py      # 50 Hz busy-wait SO-101 wrapper + velocity/joint safety limits
│   └── ball_tracker.py         # 60 Hz OpenCV HSV ball tracker (x, y, vx, vy)
├── sim_rl/                     # Track 1: MuJoCo Sim + Sim-to-Real RL
│   ├── assets/kendama.xml      # MuJoCo MJCF (SO-101 + hollow cup + 25 cm tendon string + ball)
│   ├── env_kendama.py          # Gymnasium env with domain randomization & backlash/delay
│   ├── train_ppo.py            # Stable-Baselines3 PPO training script
│   └── eval_sim.py             # Open-loop 0.90 Hz physics check + PPO eval & failure breakdown
├── vla_il/                     # Track 2: VLA / Imitation Learning (scaffolded)
│   ├── record_demos.py         # 50 Hz demo recorder scaffold
│   └── eval_vla_kendama.py     # ACT / Diffusion / SmolVLA evaluation scaffold
└── llm_robotics/               # Track 3: LLM-Robotics (scaffolded)
    ├── primitives.py           # Parameterized resonant pump + apex catch primitive
    └── llm_agent_loop.py       # VLM visual-miss diagnosis & tuning loop scaffold
```

## Dependencies (Install Manually)

- **Track 1 (`sim_rl/`):** `mujoco`, `gymnasium`, `stable-baselines3`, `torch`, `numpy`, `tensorboard`
- **Shared Vision (`common/ball_tracker.py`):** `opencv-python`, `numpy`
- **Real Hardware / Tracks 2–3:** `lerobot`

## Track 1 Quickstart

1. **Sanity-check MuJoCo physics with the validated `0.90 Hz` resonant pump:**
   ```bash
   python -m sim_rl.eval_sim --mode pump --freq 0.90 --amp 25 --render
   ```

2. **Train PPO with domain randomization (string length, mass, damping, 1–2 step latency, backlash):**
   ```bash
   python -m sim_rl.train_ppo --total-timesteps 2000000 --n-envs 8 --save-dir runs/ppo_kendama
   ```

3. **Evaluate trained PPO policy (20 trials + failure-mode breakdown):**
   ```bash
   python -m sim_rl.eval_sim --mode ppo --model runs/ppo_kendama/best/best_model.zip --vecnorm runs/ppo_kendama/best_vec_normalize.pkl --episodes 20 --render
   ```
