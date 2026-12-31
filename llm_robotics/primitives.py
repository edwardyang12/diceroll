"""Parameterized resonant pump + apex catch primitive for SO-101 Kendama."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from common.robot_interface import SO101SafeRobot, busy_sleep_until


@dataclass
class KendamaParams:
    freq_hz: float = 0.90           # Validated resonant frequency for 25 cm string
    amp_deg: float = 25.0           # shoulder_pan oscillation amplitude
    cycles: float = 3.5             # Pump cycles before catch maneuver
    catch_pan_offset: float = 10.0  # Extra pan intercept at apex (deg)
    catch_drop_deg: float = 8.0     # Small elbow/shoulder drop to damp bounce (deg)
    catch_duration_s: float = 0.30  # Duration of final intercept + damping drop


def execute_primitive(robot: SO101SafeRobot, params: KendamaParams, hz: float = 50.0) -> None:
    """Run the parameterized resonant pump followed by an apex intercept & damping drop."""
    dt = 1.0 / hz
    base = robot.record_base_pose()
    total_dur = params.cycles / params.freq_hz

    t_start = time.perf_counter()
    step = 0
    last_pan_offset = 0.0

    # Phase 1: Resonant side-to-side shoulder_pan pumping with 0.5-cycle ramp-in.
    while True:
        elapsed = time.perf_counter() - t_start
        if elapsed >= total_dur:
            break

        ramp = min(1.0, elapsed * params.freq_hz * 2.0)
        last_pan_offset = ramp * params.amp_deg * math.sin(2.0 * math.pi * params.freq_hz * elapsed)

        action = dict(base)
        action["shoulder_pan.pos"] = base["shoulder_pan.pos"] + last_pan_offset
        robot.send_action(action)

        step += 1
        busy_sleep_until(t_start + step * dt)

    # Phase 2: Final apex pan intercept + soft downward drop to damp ball bounce.
    catch_steps = max(1, int(round(params.catch_duration_s * hz)))
    t_catch = time.perf_counter()
    target_pan = base["shoulder_pan.pos"] + last_pan_offset + params.catch_pan_offset
    target_lift = base["shoulder_lift.pos"] + params.catch_drop_deg
    target_elbow = base["elbow_flex.pos"] - params.catch_drop_deg

    start_pan = base["shoulder_pan.pos"] + last_pan_offset
    for i in range(1, catch_steps + 1):
        alpha = i / catch_steps
        action = dict(base)
        action["shoulder_pan.pos"] = start_pan + alpha * (target_pan - start_pan)
        action["shoulder_lift.pos"] = base["shoulder_lift.pos"] + alpha * (
            target_lift - base["shoulder_lift.pos"]
        )
        action["elbow_flex.pos"] = base["elbow_flex.pos"] + alpha * (
            target_elbow - base["elbow_flex.pos"]
        )
        robot.send_action(action)
        busy_sleep_until(t_catch + i * dt)
