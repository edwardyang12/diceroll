"""VLM visual-miss diagnosis and parameter self-correction loop for SO-101 Kendama.

Scaffold for Track 3 (LLM-Robotics).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from common.robot_interface import SO101SafeRobot, SafetyConfig
from llm_robotics.primitives import KendamaParams, execute_primitive


def query_vlm_for_next_params(history: list[dict], keyframe_paths: list[str]) -> KendamaParams:
    """TODO(track-3): Send keyframe_paths + parameter history to VLM API.

    Prompt the VLM to diagnose miss direction/height (short of rim, hit rim/bounced,
    or mistimed intercept) and return updated KendamaParams JSON.
    """
    _ = (history, keyframe_paths)
    return KendamaParams()


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3: VLM closed-loop Kendama tuner")
    parser.add_argument("--port", type=str, default="COM3")
    parser.add_argument("--id", type=str, default="my_awesome_follower_arm")
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()

    params = KendamaParams()
    history: list[dict] = []

    with SO101SafeRobot(port=args.port, robot_id=args.id) as robot:
        for it in range(1, args.iterations + 1):
            print(f"\n[Iteration {it}/{args.iterations}] Params: {asdict(params)}")
            input("Reset cup & hanging ball, then press Enter to execute...")
            # TODO(track-3): Record keyframes around apex concurrently with execute_primitive()
            execute_primitive(robot, params)
            robot.return_to_base()

            outcome = input("Outcome? [c=catch, s=short, r=rim_bounce, m=mistimed, q=quit]: ").strip().lower()
            if outcome == "q":
                break
            history.append({"iteration": it, "params": asdict(params), "outcome": outcome})
            if outcome == "c":
                print("Catch achieved!")
            params = query_vlm_for_next_params(history, keyframe_paths=[])


if __name__ == "__main__":
    main()
