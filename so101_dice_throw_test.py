#!/usr/bin/env python3
"""
SO-101 Repeatability & Throw-Pose Setup Script (LeRobot)

Usage:
  1) Record safe poses for your table/tray setup:
     python so101_dice_throw_test.py --mode teach --port COM3 --id my_so101_follower

  2) Run 20 repeatability trials and log landing faces:
     python so101_dice_throw_test.py --mode test --port COM3 --id my_so101_follower --trials 20
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

try:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    # Fallback for older LeRobot checkouts
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

JOINT_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

WAYPOINTS = [
    ("home", "Safe neutral pose above the workspace (gripper OPEN)."),
    ("windup", "Start of throw holding the die (gripper CLOSED on die)."),
    ("release", "Point where the die should leave the hand (gripper OPEN)."),
    ("follow_through", "Short deceleration pose right after release (gripper OPEN)."),
]


def get_joint_dict(robot: SO101Follower) -> dict[str, float]:
    obs = robot.get_observation()
    return {k: float(obs[k]) for k in JOINT_KEYS}


def move_smooth(
    robot: SO101Follower,
    target: dict[str, float],
    duration_s: float = 1.0,
    rate_hz: float = 50.0,
) -> None:
    """Linearly interpolate from current joint positions to target."""
    start = get_joint_dict(robot)
    steps = max(1, int(duration_s * rate_hz))
    dt = 1.0 / rate_hz

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        alpha = step / steps
        cmd = {k: start[k] + alpha * (target[k] - start[k]) for k in JOINT_KEYS}
        robot.send_action(cmd)
        while time.perf_counter() - t0 < dt: 
            pass


def teach_poses(robot: SO101Follower, pose_file: Path) -> None:
    print("\n--- TEACH MODE ---")
    print("Disabling torque. Support the arm before pressing Enter.")
    input("Press Enter to disable torque...")
    robot.bus.disable_torque()

    poses: dict[str, dict[str, float]] = {}
    try:
        for name, desc in WAYPOINTS:
            input(f"\nMove arm to [{name}] — {desc}\nPress Enter to record: ")
            poses[name] = get_joint_dict(robot)
            rounded = {k.replace(".pos", ""): round(v, 2) for k, v in poses[name].items()}
            print(f"Recorded {name}: {rounded}")
    finally:
        robot.bus.enable_torque()

    pose_file.write_text(json.dumps(poses, indent=2))
    print(f"\nSaved {len(poses)} poses to {pose_file.resolve()}")


def run_repeatability_test(
    robot: SO101Follower,
    pose_file: Path,
    trials: int,
    throw_duration: float,
    release_ratio: float,
) -> None:
    if not pose_file.exists():
        raise FileNotFoundError(f"{pose_file} not found. Run --mode teach first.")

    poses = json.loads(pose_file.read_text())
    home = poses["home"]
    windup = poses["windup"]
    release = poses["release"]
    follow = poses["follow_through"]

    # Build a windup-open pose so you can hand-place the die cleanly
    windup_open = dict(windup)
    windup_open["gripper.pos"] = home["gripper.pos"]

    outcomes: list[str] = []
    print(f"\n--- REPEATABILITY TEST ({trials} trials) ---")
    print("Keep hands clear of the workspace during throws. Ctrl+C to abort.\n")

    move_smooth(robot, home, duration_s=1.5)

    for i in range(1, trials + 1):
        print(f"\n[Trial {i}/{trials}] Moving to windup (gripper open)...")
        move_smooth(robot, windup_open, duration_s=1.0)

        input("Place the die in the EXACT same orientation, then press Enter to grip...")
        move_smooth(robot, windup, duration_s=0.4)
        time.sleep(0.3)

        # Execute the throw: windup -> release (keep gripper closed until release_ratio)
        rate_hz = 50.0
        steps = max(2, int(throw_duration * rate_hz))
        release_step = max(1, int(steps * release_ratio))
        dt = 1.0 / rate_hz

        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            alpha = step / steps
            cmd = {}
            for k in JOINT_KEYS:
                if k == "gripper.pos":
                    # Snap-open gripper at release_step to minimize stick-slip
                    cmd[k] = release[k] if step >= release_step else windup[k]
                else:
                    cmd[k] = windup[k] + alpha * (release[k] - windup[k])
            robot.send_action(cmd)
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

        # Short follow-through, then return to home
        move_smooth(robot, follow, duration_s=0.25, rate_hz=50.0)
        time.sleep(0.5)
        move_smooth(robot, home, duration_s=1.0)

        face = input("Enter landed top face (1-6, or 'x' for invalid/out-of-tray): ").strip()
        if face.lower() != "x" and face != "":
            outcomes.append(face)

    print("\n=== REPEATABILITY SUMMARY ===")
    if not outcomes:
        print("No valid outcomes recorded.")
        return

    counts = Counter(outcomes)
    total = len(outcomes)
    top_face, top_count = counts.most_common(1)[0]
    for face, count in sorted(counts.items()):
        print(f"  Face {face}: {count:2d}/{total} ({100.0 * count / total:5.1f}%)")
    print(f"\nMost frequent face: {top_face} ({100.0 * top_count / total:.1f}% vs. 16.7% random d6 baseline)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["teach", "test"], required=True)
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM3 or /dev/ttyACM0)")
    parser.add_argument("--id", default="my_so101_follower", help="Calibrated LeRobot follower ID")
    parser.add_argument("--poses", type=Path, default=Path("poses.json"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--throw-duration", type=float, default=0.35, help="Windup->release duration (s)")
    parser.add_argument(
        "--release-ratio",
        type=float,
        default=0.75,
        help="Fraction of throw_duration at which gripper snaps open (0.5-0.95)",
    )
    args = parser.parse_args()

    cfg = SO101FollowerConfig(
        port=args.port,
        id=args.id,
        use_degrees=True,
        max_relative_target=None,  # Needed for fast throw; keep workspace clear
    )
    robot = SO101Follower(cfg)
    robot.connect()

    try:
        if args.mode == "teach":
            teach_poses(robot, args.poses)
        else:
            run_repeatability_test(
                robot,
                args.poses,
                trials=args.trials,
                throw_duration=args.throw_duration,
                release_ratio=args.release_ratio,
            )
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()