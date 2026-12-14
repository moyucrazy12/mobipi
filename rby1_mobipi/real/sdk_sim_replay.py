"""Replay one dry-run correction on a loopback-only RB-Y1 Docker simulator."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep

import numpy as np

from rby1_mobipi.paths import experiment_root
from rby1_mobipi.real.refinement import HARD_LIMITS


def simulator_address(container):
    inspected = subprocess.run(
        ["docker", "--host", "unix:///var/run/docker.sock", "container", "inspect", "--", container],
        check=True, capture_output=True, text=True, timeout=5,
    )
    info, = json.loads(inspected.stdout)
    if (not info["State"]["Running"] or not info["Config"]["Image"].startswith("rainbowroboticsofficial/rby1-sim:")
            or info["HostConfig"]["NetworkMode"] == "host"):
        raise ValueError("Use a running Rainbow Robotics SDK simulator container on a non-host network")
    bindings = info["NetworkSettings"]["Ports"].get("50051/tcp") or []
    if len(bindings) != 1 or bindings[0]["HostIp"] != "127.0.0.1":
        raise ValueError("The simulator SDK port must be published to 127.0.0.1 only")
    port = int(bindings[0]["HostPort"])
    if not 1 <= port <= 65535:
        raise ValueError("Invalid simulator SDK port")
    return f"127.0.0.1:{port}"


def read_proposal(path):
    report = json.loads(path.read_text())
    if report.get("mode") != "dry_run" or report.get("stop_reason") != "dry_run_proposal":
        raise ValueError("Use refinement.json from a completed dry-run proposal")
    rows = report["iterations"]
    if len(rows) != 1:
        raise ValueError("Expected one observed dry-run correction")
    proposed = rows[0]["proposed_forward_m_yaw_rad"]
    if not isinstance(proposed, list) or len(proposed) != 2 or any(type(value) not in (int, float) for value in proposed):
        raise ValueError("Expected numeric forward/yaw values in metres and radians")
    delta = np.asarray(proposed, dtype=float)
    if not np.isfinite(delta).all() or np.any(np.abs(delta) > HARD_LIMITS):
        raise ValueError("The proposal exceeds the forward/yaw limits")
    if not np.any(delta):
        raise ValueError("The proposal is already zero")
    return delta


def send_velocity(sdk, robot, forward, yaw, *, duration, hold, timeout=2.):
    mobility = (sdk.SE2VelocityCommandBuilder()
                .set_command_header(sdk.CommandHeaderBuilder().set_control_hold_time(hold))
                .set_minimum_time(duration)
                .set_velocity([forward, 0.], yaw)
                .set_acceleration_limit([.1, .1], .2))
    builder = sdk.RobotCommandBuilder().set_command(
        sdk.ComponentBasedCommandBuilder().set_mobility_command(mobility))
    handle = robot.send_command(builder, 10)
    deadline = monotonic() + timeout
    while not handle.is_done():
        if monotonic() >= deadline:
            handle.cancel()
            raise TimeoutError("Simulator SDK command did not finish")
        sleep(.02)
    feedback = handle.get()
    if feedback.finish_code != sdk.RobotCommandFeedback.FinishCode.Ok:
        raise RuntimeError(f"Simulator rejected SDK command: {feedback.finish_code}")


def measured_motion(start, end):
    delta = np.linalg.solve(start, end)
    return [float(delta[0, 2]), float(delta[1, 2]), float(np.arctan2(delta[1, 0], delta[0, 0]))]


def replay_sdk(sdk, address, correction):
    """Send one time-limited pulse and report the resulting simulator odometry."""
    robot = sdk.create_robot(address, "a")
    if not robot.connect():
        raise RuntimeError("Could not connect to the Docker simulator")
    try:
        if not robot.is_power_on(".*") and not robot.power_on(".*"):
            raise RuntimeError("Simulator power-on failed")
        if not robot.is_servo_on(".*") and not robot.servo_on(".*"):
            raise RuntimeError("Simulator servo-on failed")
        if not robot.enable_control_manager():
            raise RuntimeError("Simulator control manager did not enable")
        start = np.array(robot.get_state().odometry)
        try:
            forward, yaw = correction / .60
            send_velocity(sdk, robot, float(forward), float(yaw), duration=.25, hold=.45)
            sleep(.30)
        finally:
            send_velocity(sdk, robot, 0., 0., duration=.3, hold=.1)
        sleep(.2)
        end = np.array(robot.get_state().odometry)
        sleep(.2)
        final = np.array(robot.get_state().odometry)
        return dict(address=address, proposed_forward_m_yaw_rad=correction.tolist(),
                    measured_forward_m_lateral_m_yaw_rad=measured_motion(start, end),
                    post_stop_forward_m_lateral_m_yaw_rad=measured_motion(end, final))
    finally:
        robot.disconnect()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True, help="Local Docker simulator container name")
    parser.add_argument("--proposal", type=Path, required=True, help="refinement.json from a dry-run")
    args = parser.parse_args(argv)
    correction = read_proposal(args.proposal)
    address = simulator_address(args.container)
    import rby1_sdk
    result = replay_sdk(rby1_sdk, address, correction)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = experiment_root() / "VisualServoing" / f"sdk_sim_replay_{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
    print(output)
