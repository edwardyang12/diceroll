"""Evaluate LeRobot imitation / VLA policies (ACT, Diffusion Policy, SmolVLA) on SO-101.

Scaffold for Track 2 (VLA / Imitation Learning).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from common.robot_interface import JOINT_KEYS, SO101SafeRobot, SafetyConfig, busy_sleep_until


def run_vla_episode(robot: SO101SafeRobot, policy, camera, hz: float = 50.0, duration_s: float = 6.0) -> None:
    """Run one closed-loop episode at 50 Hz using a pretrained LeRobot policy."""
    import torch

    dt = 1.0 / hz
    policy.reset()
    t_start = time.perf_counter()

    for step in range(int(duration_s * hz)):
        obs = robot.get_joint_positions()
        _frame = camera.read()  # TODO(track-2): Preprocess RGB frame to CHW float32 tensor

        # TODO(track-2): Pack observation dict matching chosen LeRobot policy input keys
        batch = {
            "observation.state": torch.tensor([[obs[k] for k in JOINT_KEYS]], dtype=torch.float32),
            "observation.images.side": None,
        }

        with torch.inference_mode():
            _action_tensor = policy.select_action(batch)

        # TODO(track-2): Convert action_tensor -> SO-101 joint dict and send_action()
        # action_dict = {k: float(_action_tensor[0, i]) for i, k in enumerate(JOINT_KEYS)}
        # robot.send_action(action_dict)

        busy_sleep_until(t_start + (step + 1) * dt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLA / IL policy on SO-101 Kendama")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path or HF repo ID of trained policy")
    parser.add_argument("--port", type=str, default="COM3")
    parser.add_argument("--id", type=str, default="my_awesome_follower_arm")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    raise NotImplementedError(
        f"Track 2 policy loading for checkpoint '{args.checkpoint}' is scaffolded and pending implementation."
    )


if __name__ == "__main__":
    main()
