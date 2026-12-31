"""Record 50 Hz SO-101 Kendama demonstration episodes (human teleop or RL-distilled).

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

from common.robot_interface import SO101SafeRobot, SafetyConfig, busy_sleep_until


def record_episode(
    robot: SO101SafeRobot,
    output_dir: Path,
    episode_idx: int,
    hz: float = 50.0,
    duration_s: float = 6.0,
) -> None:
    """TODO(track-2): Capture synced side-view RGB frames + SO-101 joint trajectories
    into LeRobot dataset format (30-50 successful episodes).
    """
    dt = 1.0 / hz
    t_start = time.perf_counter()
    frames = []

    for step in range(int(duration_s * hz)):
        state = robot.get_joint_positions()
        frames.append((time.perf_counter() - t_start, state))
        busy_sleep_until(t_start + (step + 1) * dt)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Scaffold] Captured {len(frames)} state samples for episode {episode_idx}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record SO-101 Kendama demonstrations")
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--id", default="my_awesome_follower_arm")
    parser.add_argument("--out", type=Path, default=Path("data/kendama_demos"))
    parser.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()

    with SO101SafeRobot(port=args.port, robot_id=args.id) as robot:
        for ep in range(args.episodes):
            input(f"[Episode {ep + 1}/{args.episodes}] Ready cup & ball, press Enter to record...")
            record_episode(robot, args.out, ep)


if __name__ == "__main__":
    main()
