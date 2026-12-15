"""Drive the base to the demo's pose with the head camera: look, turn-drive-turn on odometry, look again.

Each look combines several head frames (scene_registration) into the demo's base pose in the current base
frame. The base then drives there slowly, turn-drive-turn as it cannot move sideways, and looks again, until
it is within the tolerance. Runs on the robot's Jetson, next to the camera server, and talks to the robot
through rby1_sdk: no ROS. The base driver (bringup/base_driver.sh) has to be stopped, as both would command the
wheels. Every velocity command holds for HOLD_S only, so the base stops by itself if this program dies.

Without --execute it only looks once and prints the moves. There is no collision checking: the travel limit,
which follows the Nav2 goal tolerance, and the operator's e-stop are the guards.

  python3 -m rby1_mobipi.real.scene_drive --demo RECORDING --nav-tolerance 0.1 0.2 [--execute]
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
from datetime import datetime
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import cv2
import numpy as np

from rby1_mobipi.paths import experiment_root
from rby1_mobipi.real.scene_registration import se2_matrix, turn_drive_turn
from rby1_mobipi.real.scene_servo import (
    ANCHORS, HEAD_INTRINSICS_224, ZmqRgbd, demo_registration, describe, load_demo_frame, mask_image, match_image,
    save_frames)

MODEL_A_JOINTS = ["right_wheel", "left_wheel", *(f"torso_{i}" for i in range(6)),
                  *(f"right_arm_{i}" for i in range(7)), *(f"left_arm_{i}" for i in range(7)), "head_0", "head_1"]
POSTURE_JOINTS = [*(f"torso_{i}" for i in range(6)), "head_0", "head_1"]  # they place the camera
MAX_SPEED_MPS, MAX_TURN_RPS = .03, np.deg2rad(5)
HOLD_S, RATE_HZ = .3, 20.
MIN_DRIVE_M, MIN_TURN_RAD = .003, np.deg2rad(.3)  # smaller steps are below what the wheels do reliably
MAX_TRAVEL_CEILING_M, MAX_YAW_CEILING_RAD = .5, np.deg2rad(30)
MAX_HEADING_CEILING_RAD = np.deg2rad(30)


class Stop(Exception):
    """Ends the run; the message is the stop reason."""


def relative(origin, pose):
    """pose (x, y, yaw in the odometry frame) in the frame of origin."""
    m = np.linalg.inv(se2_matrix(*origin)) @ se2_matrix(*pose)
    return float(m[0, 2]), float(m[1, 2]), float(np.arctan2(m[1, 0], m[0, 0]))


def wrap(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def combine(goals):
    """Median of the goals of several frames, and how far they spread (median absolute deviation)."""
    goals = np.asarray(goals, dtype=float)
    median = np.median(goals, axis=0)
    return tuple(map(float, median)), tuple(map(float, np.median(np.abs(goals - median), axis=0)))


class SdkBase:
    """The wheels, odometry and joint positions of the robot, through rby1_sdk."""

    def __init__(self, address, model="a"):
        import rby1_sdk

        self.rby = rby1_sdk
        self.robot = rby1_sdk.create_robot(address, model)
        if not self.robot.connect():
            raise Stop(f"cannot connect to the robot at {address}")
        self.stream, self.enabled = None, False

    def enable(self):
        """Power, wheel servos and control manager, as the base driver does; then a command stream."""
        robot = self.robot
        if not robot.is_power_on(".*") and not robot.power_on(".*"):
            raise Stop("power on failed")
        if not robot.is_servo_on("^(right_wheel|left_wheel)$") and not robot.servo_on("^(right_wheel|left_wheel)$"):
            raise Stop("wheel servo on failed")
        state = robot.get_control_manager_state().state
        if state in (self.rby.ControlManagerState.State.MinorFault, self.rby.ControlManagerState.State.MajorFault):
            if not robot.reset_fault_control_manager():
                raise Stop("could not reset the control manager fault")
        if not robot.enable_control_manager():
            raise Stop("could not enable the control manager")
        self.enabled = True

    def pose(self):
        odometry = np.asarray(self.robot.get_state().odometry, dtype=float)
        return float(odometry[0, 2]), float(odometry[1, 2]), float(np.arctan2(odometry[1, 0], odometry[0, 0]))

    def joints(self):
        return dict(zip(MODEL_A_JOINTS, np.asarray(self.robot.get_state().position, dtype=float)))

    def send(self, forward_mps, turn_rps):
        """One velocity command. A stream ends once it is idle past the hold time: then a new one is opened."""
        rby = self.rby
        if self.stream is None or self.stream.is_done():
            self.stream = self.robot.create_command_stream()
        self.stream.send_command(rby.RobotCommandBuilder().set_command(
            rby.ComponentBasedCommandBuilder().set_mobility_command(
                rby.SE2VelocityCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(HOLD_S))
                .set_minimum_time(1 / RATE_HZ)
                .set_velocity(np.array([forward_mps, 0.]), turn_rps))))

    def stop(self):
        if self.enabled:
            for _ in range(5):
                try:
                    self.send(0., 0.)
                except RuntimeError:  # expired between is_done() and send: the next try opens a new stream
                    self.stream = None
                sleep(.05)

    def close(self):
        try:
            self.stop()
        finally:
            self.robot.disconnect()


class SceneDrive:
    def __init__(self, base, camera, registration, posture, *, execute, frames=5, speed_mps=.01,
                 turn_rate_rps=np.deg2rad(2), tolerance_m=.015, tolerance_rad=np.deg2rad(1.),
                 max_travel_m=.15, max_yaw_rad=np.deg2rad(15), max_heading_rad=np.deg2rad(25), max_looks=6,
                 posture_tolerance_rad=.03, settle_s=.6, clock=monotonic, pause=sleep, cancelled=lambda: False,
                 log=print, on_look=None, adapt_gains=True):
        if not (0 < speed_mps <= MAX_SPEED_MPS and 0 < turn_rate_rps <= MAX_TURN_RPS
                and 0 < max_travel_m <= MAX_TRAVEL_CEILING_M and 0 < max_yaw_rad <= MAX_YAW_CEILING_RAD):
            raise ValueError("speed, turn rate or travel limit outside the supervised envelope")
        self.base, self.camera, self.registration, self.posture = base, camera, registration, posture
        self.execute, self.frames, self.speed, self.turn_rate = execute, frames, speed_mps, turn_rate_rps
        self.tolerance, self.limits = (tolerance_m, tolerance_rad), (max_travel_m, max_yaw_rad)
        # A sideways correction turns by up to max_heading on the way, after backing up: the yaw limit is for the
        # heading the base ends with, the turn on the way may add max_heading to it.
        self.max_heading = min(max_heading_rad, MAX_HEADING_CEILING_RAD)
        self.max_looks, self.posture_tolerance = max_looks, posture_tolerance_rad
        self.settle_s, self.clock, self.pause, self.cancelled, self.log = settle_s, clock, pause, cancelled, log
        self.on_look = on_look or (lambda *_: None)
        self.track = np.eye(3)  # where the base is relative to its start, from the measured segments
        self.looks, self.segments = [], []
        # Camera-seen motion over odometry motion, per axis (x, y, yaw); the next steps are divided by it.
        self.adapt_gains, self.gains = adapt_gains, np.ones(3)

    # -- sensing ------------------------------------------------------------------------------------------
    def check_posture(self):
        joints = self.base.joints()
        off = {name: round(joints[name] - target, 3) for name, target in self.posture.items()
               if abs(joints[name] - target) > self.posture_tolerance}
        if off:
            raise Stop(f"posture_mismatch {off}")

    def look(self):
        """The demo's base pose in the current base frame, from several frames, or Stop."""
        self.check_posture()
        goals, last, frames, last_any, methods = [], None, [], None, []
        index = len(self.looks)
        for _ in range(2 * self.frames):
            if self.cancelled():
                raise Stop("cancelled")
            frame = self.camera.read()
            if frame is None:
                continue
            frames.append(frame)
            estimate = self.registration.estimate(*frame)
            last_any = (frame[0], estimate)
            if estimate.goal is not None:
                goals.append(estimate.goal)
                methods.append(estimate.method)
                last = (frame[0], estimate)
            if len(goals) >= self.frames:
                break
        if len(goals) < (self.frames + 1) // 2:
            self.on_look(index, last or last_any, frames)  # the frames of a failed look are the ones to replay
            raise Stop(f"no_estimate (only {len(goals)} frames gave one)")
        goal, spread = combine(goals)
        if spread[0] > .02 or spread[1] > .02 or spread[2] > np.deg2rad(2):
            self.on_look(index, last, frames)
            raise Stop(f"unstable_estimate (spread {spread[0] * 100:.1f} cm, {spread[1] * 100:.1f} cm, "
                       f"{np.rad2deg(spread[2]):.1f} deg)")
        method = "/".join(f"{methods.count(m)} {m}" for m in sorted(set(methods)))
        record = {"goal": goal, "spread": spread, "frames": len(goals), "method": method, "pose": self.tracked()}
        self.looks.append(record)
        self.on_look(index, last, frames)
        return goal

    # -- motion -------------------------------------------------------------------------------------------
    # The odometry position of the SDK does not follow the point the base turns about: a 17 deg turn in place
    # moved it 7.6 cm. So the base's position is tracked from what each segment measured instead: the distance
    # along the heading the drive started with (right for any point on the base) and the change of heading.
    @staticmethod
    def measured(kind, start, pose):
        x, _, yaw = relative(start, pose)
        return se2_matrix(x, 0., yaw) if kind == "drive" else se2_matrix(0., 0., yaw)

    def tracked(self, m=None):
        m = self.track if m is None else m
        return float(m[0, 2]), float(m[1, 2]), float(np.arctan2(m[1, 0], m[0, 0]))

    def check_travel(self, m):
        x, y, yaw = self.tracked(m)
        if np.hypot(x, y) > self.limits[0] or abs(yaw) > self.limits[1] + self.max_heading:
            raise Stop("travel_limit")

    def predicted_extent(self, segments):
        """Farthest distance from the start along the segments, and the yaw they end with."""
        m = self.track.copy()
        farthest = float(np.hypot(m[0, 2], m[1, 2]))
        for kind, value in segments:
            m = m @ (se2_matrix(value, 0., 0.) if kind == "drive" else se2_matrix(0., 0., value))
            farthest = max(farthest, float(np.hypot(m[0, 2], m[1, 2])))
        return farthest, abs(float(np.arctan2(m[1, 0], m[0, 0])))

    def move(self, kind, target):
        """One segment on odometry: drive [m] or turn [rad], slowing to a stop just before the end."""
        start = self.base.pose()
        rate = self.speed if kind == "drive" else self.turn_rate
        lead = min(.25 * rate, .5 * abs(target))  # the base coasts a little after the last command
        deadline = self.clock() + 2 * abs(target) / rate + 2.
        done = 0.
        try:
            while True:
                if self.cancelled():
                    raise Stop("cancelled")
                if self.clock() > deadline:
                    raise Stop("motion_timeout")
                pose = self.base.pose()
                self.check_travel(self.track @ self.measured(kind, start, pose))
                x, _, yaw = relative(start, pose)
                done = x if kind == "drive" else yaw
                if abs(target) - np.sign(target) * done <= lead:
                    break
                command = np.sign(target) * rate
                self.base.send(command, 0.) if kind == "drive" else self.base.send(0., command)
                self.pause(1 / RATE_HZ)
        finally:
            self.base.stop()
        self.pause(self.settle_s)
        end = self.base.pose()
        x, _, yaw = relative(start, end)
        self.track = self.track @ self.measured(kind, start, end)
        self.segments.append({"kind": kind, "target": target, "done": x if kind == "drive" else yaw,
                              "odometry_start": start, "odometry_end": end})

    # Seen on the robot (2026-12-15): between looks the camera saw ~1.6x the sideways and ~1.2x the turning
    # motion that odometry reported, so every correction overshot and the base went back and forth. Whether
    # the wheels or the camera's scale are off, the demo pose stays where the camera sees what the demo saw;
    # only the step size is wrong. So each step's motion, seen by both, rescales the following steps.
    # The gains only ever shrink steps (1 to 2): a wrong estimate must not make the base move further. On the
    # robot (2026-12-15) one look after a move disagreed with odometry in direction, a gain of 0.5 doubled the
    # next sideways step and the base headed for the table.
    GAIN_RANGE = (1., 2.)
    # Each step covers this share of the estimated offset: an error of the estimate or the wheels then leaves the
    # base short of the goal, and the next step goes on the same way instead of coming back (no overshoot).
    STEP_FRACTION = .8
    GAIN_MIN_MOTION = (.02, .02, np.deg2rad(1.5))  # smaller motions are too noisy to compare

    def update_gains(self, before, after, moved):
        """From the goals of two looks and the odometry motion between them (3x3)."""
        seen = se2_matrix(*before) @ np.linalg.inv(se2_matrix(*after))
        seen = np.array([seen[0, 2], seen[1, 2], np.arctan2(seen[1, 0], seen[0, 0])])
        odometry = np.array([moved[0, 2], moved[1, 2], np.arctan2(moved[1, 0], moved[0, 0])])
        for k in range(3):
            if abs(odometry[k]) < self.GAIN_MIN_MOTION[k] or seen[k] * odometry[k] <= 0:
                continue  # too small to compare, or camera and wheels disagree on the direction: no evidence
            ratio = float(np.clip(seen[k] / odometry[k], *self.GAIN_RANGE))
            self.gains[k] = ratio if self.gains[k] == 1. else float(np.sqrt(self.gains[k] * ratio))

    # -- loop ---------------------------------------------------------------------------------------------
    def run(self):
        reason, previous, slow, last = None, None, 0, None
        try:
            for i in range(self.max_looks):
                x, y, yaw = self.look()
                if self.adapt_gains and last is not None:
                    self.update_gains(last[0], (x, y, yaw), np.linalg.inv(last[1]) @ self.track)
                last = ((x, y, yaw), self.track.copy())
                self.looks[-1]["gains"] = self.gains.tolist()
                error = max(np.hypot(x, y) / self.tolerance[0], abs(yaw) / self.tolerance[1])
                step = np.array([x, y, yaw]) * self.STEP_FRACTION / self.gains
                segments = turn_drive_turn(*step, max_heading_rad=self.max_heading,
                                           lateral_tolerance_m=self.tolerance[0] / 2)
                segments = [s for s in segments if abs(s[1]) >= (MIN_DRIVE_M if s[0] == "drive" else MIN_TURN_RAD)]
                gains = "" if np.all(self.gains == 1.) else " /gains " + " ".join(f"{g:.2f}" for g in self.gains)
                self.log(f"[{i}] demo pose at x {x * 100:+.1f} cm, y {y * 100:+.1f} cm, yaw {np.rad2deg(yaw):+.1f} deg"
                         f" ({self.looks[-1]['method']}){gains} -> {describe(segments)}")
                if error <= 1.:
                    reason = "converged"
                    break
                if not segments:
                    reason = "below_motion_resolution"
                    break
                if previous is not None and error > .8 * previous:
                    slow += 1
                    if slow >= 2:
                        reason = "not_converging"
                        break
                previous = error
                farthest, turned = self.predicted_extent(segments)
                if farthest > self.limits[0] or turned > self.limits[1]:
                    reason = "travel_limit"
                    break
                if not self.execute:
                    reason = "dry_run"
                    break
                for kind, value in segments:
                    self.move(kind, value)
            else:
                reason = "max_looks"
        except Stop as stop:
            reason = str(stop)
        finally:
            self.base.stop()
        return {"stop_reason": reason, "looks": self.looks, "segments": self.segments,
                "final_pose": self.tracked()}


def base_driver_running():
    return subprocess.run(["pgrep", "-f", r"python[0-9.]* .*mobile_subscriber_test\.py"],
                          stdout=subprocess.DEVNULL).returncode == 0


def main():
    from rby1_mobipi.real.live_servo import nav2_goal_tolerance, travel_limits

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", type=Path, required=True, help="WBC recording folder or .npz (trusted)")
    parser.add_argument("--camera-zmq", default="localhost:5555", metavar="HOST:PORT")
    parser.add_argument("--robot-address", default="192.168.30.1:50051")
    parser.add_argument("--model", default="a")
    parser.add_argument("--demo-camera", choices=tuple(HEAD_INTRINSICS_224), default="720")
    parser.add_argument("--live-camera", choices=tuple(HEAD_INTRINSICS_224), default="720")
    parser.add_argument("--anchor", choices=ANCHORS, default="table",
                        help="demo features from the table only (default) or the whole scene; never the arms")
    parser.add_argument("--execute", action="store_true", help="drive the base (supervised, e-stop in hand)")
    limits = parser.add_mutually_exclusive_group(required=True)
    limits.add_argument("--nav-tolerance", nargs=2, type=float, metavar=("XY_M", "YAW_RAD"),
                        help="Nav2 goal tolerance: the travel limit is --tolerance-margin times it")
    limits.add_argument("--nav2-params", type=Path, help="Nav2 parameter file to read the goal tolerance from")
    parser.add_argument("--tolerance-margin", type=float, default=1.5, help="1 to 3")
    parser.add_argument("--max-travel-cm", type=float,
                        help=f"travel limit instead of the one from the Nav2 tolerance, at most {MAX_TRAVEL_CEILING_M * 100:g}")
    parser.add_argument("--max-yaw-deg", type=float,
                        help=f"yaw limit instead of the one from the Nav2 tolerance, at most {np.rad2deg(MAX_YAW_CEILING_RAD):g}")
    parser.add_argument("--frames", type=int, default=5, help="frames per look")
    parser.add_argument("--speed-cm-s", type=float, default=1.)
    parser.add_argument("--turn-deg-s", type=float, default=2.)
    parser.add_argument("--tolerance-cm", type=float, default=1.5)
    parser.add_argument("--tolerance-deg", type=float, default=1.)
    parser.add_argument("--max-looks", type=int, default=6)
    args = parser.parse_args()

    tolerance = tuple(args.nav_tolerance) if args.nav_tolerance else nav2_goal_tolerance(args.nav2_params)
    max_travel, max_yaw = travel_limits(*tolerance, margin=args.tolerance_margin)
    if args.max_travel_cm is not None:
        max_travel = args.max_travel_cm / 100
    if args.max_yaw_deg is not None:
        max_yaw = np.deg2rad(args.max_yaw_deg)
    if not (0 < max_travel <= MAX_TRAVEL_CEILING_M and 0 < max_yaw <= MAX_YAW_CEILING_RAD):
        parser.error(f"the travel limit has to be within {MAX_TRAVEL_CEILING_M * 100:g} cm and "
                     f"{np.rad2deg(MAX_YAW_CEILING_RAD):g} deg")
    if args.execute and base_driver_running():
        parser.error("the base driver is running and would fight over the wheels: "
                     "bash <rby1_ros2_slam>/bringup/base_driver.sh stop")

    rgb, depth, obs = load_demo_frame(args.demo)
    try:
        registration, mask, table_height = demo_registration(
            rgb, depth, obs, HEAD_INTRINSICS_224[args.demo_camera], HEAD_INTRINSICS_224[args.live_camera],
            args.anchor)
    except ValueError as error:
        parser.error(str(error))
    table = f", table at {table_height:.2f} m" if table_height is not None else ""
    print(f"Demo: {len(registration.keypoints)} keypoints ({args.anchor}{table})")
    posture = {name: float(value) for name, value in zip(MODEL_A_JOINTS, np.asarray(obs["joint_pos"], dtype=float))
               if name in POSTURE_JOINTS}
    print(f"Travel limit {max_travel * 100:.1f} cm, {np.rad2deg(max_yaw):.1f} deg "
          f"(Nav2 tolerance {tolerance[0]:g} m, {tolerance[1]:g} rad)")

    output = experiment_root() / "VisualServoing" / f"drive_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    stopping = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())

    cv2.imwrite(str(output / "reference.png"), mask_image(rgb, mask, registration.keypoints))

    def save_look(i, last, frames):
        if last is not None:
            cv2.imwrite(str(output / f"look_{i:02d}.png"), match_image(rgb, last[0], last[1]))
        save_frames(output / f"look_{i:02d}_frames.npz", frames)  # replay: scene_servo --replay

    source = ZmqRgbd(args.camera_zmq)
    base = SdkBase(args.robot_address, args.model)
    try:
        if args.execute:
            base.enable()
        drive = SceneDrive(base, source, registration, posture, execute=args.execute, frames=args.frames,
                           speed_mps=args.speed_cm_s / 100, turn_rate_rps=np.deg2rad(args.turn_deg_s),
                           tolerance_m=args.tolerance_cm / 100, tolerance_rad=np.deg2rad(args.tolerance_deg),
                           max_travel_m=max_travel, max_yaw_rad=max_yaw, max_looks=args.max_looks,
                           cancelled=stopping.is_set, on_look=save_look)
        result = drive.run()
    finally:
        base.close()
        source.close()
    result.update(demo=str(args.demo), execute=args.execute, nav_tolerance=tolerance)
    (output / "drive.json").write_text(json.dumps(result, indent=2))
    final = result["final_pose"]
    print(f"{result['stop_reason']}: moved {final[0] * 100:+.1f} cm, {final[1] * 100:+.1f} cm, "
          f"{np.rad2deg(final[2]):+.1f} deg · {output}")
    raise SystemExit(0 if result["stop_reason"] in ("converged", "dry_run") else 1)


if __name__ == "__main__":
    main()
