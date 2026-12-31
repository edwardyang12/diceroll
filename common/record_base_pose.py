#!/usr/bin/env python3
"""Record the SO-101 Kendama starting (base) pose and verify calibrated joint headroom.

Usage:
    python -m common.record_base_pose --port COM3 --id my_awesome_follower_arm --out kendama_base_pose.json

    # Snapshot current pose without disabling torque:
    python -m common.record_base_pose --port COM3 --no-disable-torque
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from common.robot_interface import (
    DEFAULT_ROBOT_ID,
    JOINT_KEYS,
    JOINT_NAMES,
    SO101Follower,
    SO101FollowerConfig,
    compute_relative_joint_limits_deg,
    load_calibrated_joint_limits_deg,
)


def sample_average_pose(robot: SO101Follower, samples: int = 10, delay_s: float = 0.01) -> dict[str, float]:
    """Read `samples` joint snapshots and return the averaged pose in degrees."""
    accum = {k: 0.0 for k in JOINT_KEYS}
    for i in range(samples):
        obs = robot.get_observation()
        for k in JOINT_KEYS:
            accum[k] += float(obs[k])
        if i + 1 < samples:
            time.sleep(delay_s)
    return {k: accum[k] / samples for k in JOINT_KEYS}


def print_headroom_report(
    pose: dict[str, float],
    calibrated_limits_deg: dict[str, tuple[float, float]],
) -> bool:
    """Display recorded angles alongside calibrated safe ranges and relative headroom."""
    pose_by_name = {j: pose[f"{j}.pos"] for j in JOINT_NAMES if f"{j}.pos" in pose}
    ok = True

    print("\n--- RECORDED BASE POSE & CALIBRATED HEADROOM ---")
    print(f"{'JOINT':<15} | {'POSE (deg)':>10} | {'CAL SAFE [lo, hi]':>21} | {'AVAIL HEADROOM':>18}")
    print("-" * 74)

    for joint in JOINT_NAMES:
        val = pose_by_name[joint]
        lo, hi = calibrated_limits_deg[joint]
        neg_room = val - lo
        pos_room = hi - val
        flag = ""
        if val < lo or val > hi:
            flag = "  <-- OUT OF SAFE RANGE!"
            ok = False
        elif joint in ("shoulder_pan", "wrist_flex") and min(neg_room, pos_room) < 20.0:
            flag = "  <-- TIGHT HEADROOM (<20 deg)"
        print(
            f"{joint:<15} | {val:+10.2f} | [{lo:+8.1f}, {hi:+8.1f}] | "
            f"-{neg_room:5.1f} / +{pos_room:5.1f}{flag}"
        )

    if ok:
        rel_limits = compute_relative_joint_limits_deg(calibrated_limits_deg, base_pose_deg=pose_by_name)
        print("\nResulting Track 1 RL relative excursion limits (deg):")
        for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"):
            r_lo, r_hi = rel_limits[joint]
            print(f"  {joint:<15}: [{r_lo:+6.1f}, {r_hi:+6.1f}]")
    else:
        print("\nWARNING: One or more joints are outside calibrated safe limits (with margin).")

    return ok


def save_pose(out_path: Path, pose_key: str, pose: dict[str, float]) -> None:
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict) or any(k.endswith(".pos") for k in existing):
                existing = {}
        except json.JSONDecodeError:
            existing = {}
    else:
        existing = {}

    existing[pose_key] = pose
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and verify SO-101 Kendama base pose")
    parser.add_argument("--port", type=str, default="COM3", help="Serial port (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument("--id", dest="robot_id", type=str, default=DEFAULT_ROBOT_ID, help="LeRobot calibration ID")
    parser.add_argument("--out", type=Path, default=Path("kendama_base_pose.json"), help="Output pose JSON file")
    parser.add_argument("--key", type=str, default="kendama_home", help="Pose key in the JSON file")
    parser.add_argument("--safety-margin-deg", type=float, default=8.0, help="Inward buffer from calibrated stops")
    parser.add_argument("--samples", type=int, default=10, help="Readings to average for noise reduction")
    parser.add_argument(
        "--no-disable-torque",
        action="store_true",
        help="Snapshot current pose without disabling servo torque",
    )
    args = parser.parse_args()

    if SO101Follower is None or SO101FollowerConfig is None:
        raise ImportError("lerobot is not installed. Run inside your lerobot conda environment.")

    calibrated_limits, cal_file = load_calibrated_joint_limits_deg(
        robot_id=args.robot_id,
        margin_deg=args.safety_margin_deg,
        strict=False,
    )
    print(f"Loaded calibration: {cal_file or 'DEFAULT FALLBACK'} (margin={args.safety_margin_deg:.1f} deg)")

    cfg = SO101FollowerConfig(
        port=args.port,
        id=args.robot_id,
        use_degrees=True,
        max_relative_target=15.0,
    )
    robot = SO101Follower(cfg)
    robot.connect()

    try:
        while True:
            if not args.no_disable_torque:
                print("\nSupport the arm with one hand before disabling torque.")
                input("Press Enter to disable torque so you can position the cup...")
                robot.bus.disable_torque()
                try:
                    input(
                        "Position the cup upright & level with the ball hanging freely "
                        "(ideally near center pan & mid wrist), then press Enter to record: "
                    )
                    pose = sample_average_pose(robot, samples=args.samples)
                finally:
                    robot.bus.enable_torque()
                    print("Torque re-enabled.")
            else:
                input("\nPress Enter to snapshot current pose (torque stays enabled): ")
                pose = sample_average_pose(robot, samples=args.samples)

            ok = print_headroom_report(pose, calibrated_limits)
            prompt = "\nSave this pose? [y=save, r=re-record, q=quit]: " if ok else (
                "\nPose has out-of-range joint(s). [r=re-record (recommended), y=save anyway, q=quit]: "
            )
            choice = input(prompt).strip().lower()
            if choice == "r":
                continue
            if choice == "y":
                save_pose(args.out, args.key, pose)
                print(f"\nSaved '{args.key}' to {args.out.resolve()}")
                print(
                    f"Use in Track 1 with:\n"
                    f"  python -m sim_rl.eval_sim --mode pump --base-pose {args.out} --render\n"
                    f"  python -m sim_rl.train_ppo --base-pose {args.out}"
                )
            else:
                print("Aborted without saving.")
            break
    except KeyboardInterrupt:
        print("\nInterrupted — ensuring torque is enabled before disconnect.")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
