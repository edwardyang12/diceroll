#!/usr/bin/env python3
"""
Open-loop resonant pump sanity check for SO-101 Cup-and-Ball (Kendama).
Hold the cup in a safe starting pose with the ball hanging freely, then run.
"""

import argparse
import math
import time

try:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    # Fallback for older LeRobot checkouts
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig


def busy_sleep_until(target_time: float) -> None:
    """Sub-millisecond sleep to avoid Windows time.sleep (~15.6 ms) jitter."""
    while time.perf_counter() < target_time:
        pass


def main():
    parser = argparse.ArgumentParser(description="SO-101 resonant pump test")
    parser.add_argument("--port", type=str, default="COM3", help="Serial port (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument("--id", type=str, default="my_so101_follower", help="Robot calibration ID")
    parser.add_argument("--joint", type=str, default="shoulder_pan",
                        choices=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"],
                        help="Primary joint to oscillate")
    parser.add_argument("--freq", type=float, default=1.0, help="Pump frequency in Hz (~1.0 Hz for 25cm string)")
    parser.add_argument("--amp", type=float, default=20.0, help="Oscillation amplitude in degrees")
    parser.add_argument("--cycles", type=float, default=3.5, help="Number of pump cycles before stopping")
    parser.add_argument("--pop-deg", type=float, default=12.0, help="Extra upward kick (deg) on the final half-cycle")
    parser.add_argument("--hz", type=float, default=50.0, help="Control loop frequency")
    args = parser.parse_args()

    config = SO101FollowerConfig(port=args.port, id=args.id)
    robot = SO101Follower(config)
    robot.connect()

    joint_key = f"{args.joint}.pos"
    dt = 1.0 / args.hz

    try:
        obs = robot.get_observation()
        base_action = {k: v for k, v in obs.items() if k.endswith(".pos")}

        if joint_key not in base_action:
            raise KeyError(f"{joint_key} not found in observations: {list(base_action.keys())}")

        print(f"Connected. Base {joint_key} = {base_action[joint_key]:.2f} deg")
        print(f"Plan: {args.cycles} cycles @ {args.freq:.2f} Hz, amp={args.amp:.1f} deg, pop={args.pop_deg:.1f} deg")
        input("Position the cup so the ball hangs freely, then press [Enter] to pump...")

        # Re-read pose right before starting in case you adjusted it
        obs = robot.get_observation()
        base_action = {k: v for k, v in obs.items() if k.endswith(".pos")}
        base_pos = base_action[joint_key]

        total_duration = args.cycles / args.freq
        t_start = time.perf_counter()
        step = 0

        while True:
            t_now = time.perf_counter()
            elapsed = t_now - t_start
            if elapsed >= total_duration:
                break

            # Smooth 0.5-cycle ramp-in so the first jerk doesn't slacken the string
            ramp = min(1.0, elapsed * args.freq * 2.0)
            phase = 2.0 * math.pi * args.freq * elapsed
            offset = ramp * args.amp * math.sin(phase)

            # Add an extra upward pop during the final quarter-cycle
            if elapsed > total_duration - (0.25 / args.freq):
                offset += args.pop_deg

            action = dict(base_action)
            action[joint_key] = base_pos + offset
            robot.send_action(action)

            step += 1
            busy_sleep_until(t_start + step * dt)

        # Smoothly return to base pose over 0.5s
        t_ret = time.perf_counter()
        cur_pos = action[joint_key]
        ret_steps = int(0.5 * args.hz)
        for i in range(1, ret_steps + 1):
            alpha = i / ret_steps
            action = dict(base_action)
            action[joint_key] = cur_pos * (1.0 - alpha) + base_pos * alpha
            robot.send_action(action)
            busy_sleep_until(t_ret + i * dt)

        print("Done.")

    except KeyboardInterrupt:
        print("\nInterrupted — returning to base pose.")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()