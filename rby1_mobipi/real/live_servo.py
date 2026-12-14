"""Closed-loop visual servoing of the RB-Y1 base onto a recorded cube view.

Each iteration verifies that the base is stopped and the head/torso posture
matches the reference, compares a fresh head frame with the reference, and
then drives one small, slow base step toward the reference view. It repeats
until the cube centre is within --tolerance-px of the reference.

No calibration file is needed. The pixel-per-motion estimate starts from a
prior fitted on the 2026-12-14 lab runs near the CubeInCup demo pose and is
updated (Broyden) from every measured step, so it adapts to the actual view.

Motion goes through the RB-Y1 ROS 2 driver: its stream_control service is
enabled and /cmd_vel is published at low speed. The driver's command expires
shortly after publishing stops, and zero velocity is always sent on exit.
There is no clearance checking: run only with the area around the base clear
and the emergency stop within reach. Without --execute nothing moves.
"""

import argparse
import json
import signal
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import cv2
import numpy as np

from rby1_mobipi.paths import experiment_root
from rby1_mobipi.real.nav2_refinement import RosObservations, ZmqHeadCamera, add_camera_arguments
from rby1_mobipi.real.refinement import (
    HARD_LIMITS, StopRefinement, add_reference_arguments, confident, load_cli_reference, preprocess,
)

# Cube pixel shift (dx, dy) per metre forward and per radian of left turn, fitted
# from nine runs near the demo pose (0.10 px RMSE). Columns: forward, yaw.
PRIOR_JACOBIAN = np.array([[29.8, 51.9], [186.2, 31.6]])
# Per-axis completion tolerance. Smaller turns are skipped: the base does not
# respond to the very low angular rates they would need.
STEP_TOLERANCE = np.array([.002, np.deg2rad(.3)])
# Hard ceilings on total travel from the servo's start pose.
MAX_TRAVEL_CEILING_M, MAX_YAW_CEILING_RAD = .5, np.deg2rad(30.)


def nav2_goal_tolerance(path):
    """Largest (xy_goal_tolerance, yaw_goal_tolerance) among the goal checkers in a Nav2 params file."""
    import yaml

    found = []

    def walk(node):
        if isinstance(node, dict):
            if "xy_goal_tolerance" in node and "yaw_goal_tolerance" in node:
                found.append((float(node["xy_goal_tolerance"]), float(node["yaw_goal_tolerance"])))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(yaml.safe_load(Path(path).read_text()))
    if not found:
        raise ValueError(f"No goal checker with xy and yaw goal tolerances in {path}")
    return max(xy for xy, _ in found), max(yaw for _, yaw in found)


def travel_limits(xy_tolerance_m, yaw_tolerance_rad, margin=1.5):
    """Total travel bounds that cover the Nav2 goal tolerance with a margin, within the hard ceilings."""
    if not (xy_tolerance_m > 0 and yaw_tolerance_rad > 0 and 1. <= margin <= 3.):
        raise ValueError("Nav2 tolerances must be positive and the margin between 1 and 3")
    return (min(margin * xy_tolerance_m, MAX_TRAVEL_CEILING_M),
            min(margin * yaw_tolerance_rad, MAX_YAW_CEILING_RAD))


def relative_pose(origin, pose):
    """Pose in the body frame of origin as (forward_m, lateral_m, yaw_rad)."""
    (ox, oy, oyaw), (x, y, yaw) = origin, pose
    c, s = np.cos(oyaw), np.sin(oyaw)
    dx, dy = x - ox, y - oy
    return np.array([c * dx + s * dy, -s * dx + c * dy, np.arctan2(np.sin(yaw - oyaw), np.cos(yaw - oyaw))])


def odometry_pose(odometry):
    if odometry is None:
        return None
    x, y, z, w = odometry["quaternion_xyzw"]
    return (*odometry["xy_m"], float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def well_conditioned(jacobian):
    singular = np.linalg.svd(jacobian * HARD_LIMITS, compute_uv=False)
    return np.isfinite(jacobian).all() and singular[-1] >= .3 and singular[0] / singular[-1] <= 30.


def broyden(jacobian, step, flow_change, rate=.5):
    """Rank-one update from one measured step; keeps the old estimate if the step is uninformative."""
    scaled = step / HARD_LIMITS
    if np.linalg.norm(scaled) < .2:
        return jacobian
    scaled_jacobian = jacobian * HARD_LIMITS
    scaled_jacobian = scaled_jacobian + rate * np.outer(flow_change - scaled_jacobian @ scaled, scaled) / (scaled @ scaled)
    updated = scaled_jacobian / HARD_LIMITS
    return updated if well_conditioned(updated) else jacobian


class LiveServo:
    def __init__(self, hardware, reference, publish, *, execute, gain=.7, speed_mps=.01,
                 turn_rate_rps=np.deg2rad(1.), max_step_m=.01, max_travel_m=.06, max_yaw_rad=np.deg2rad(10.),
                 tolerance_px=1.5, max_iterations=40, timeout_s=300., clock=monotonic, pause=sleep,
                 cancelled=lambda: False, log=print):
        if not (0 < speed_mps <= .02 and 0 < turn_rate_rps <= np.deg2rad(3.) and 0 < max_step_m <= .03
                and 0 < max_travel_m <= MAX_TRAVEL_CEILING_M and 0 < max_yaw_rad <= MAX_YAW_CEILING_RAD
                and 0 < gain <= 1.):
            raise ValueError("Servo limits exceed the supervised low-speed envelope")
        self.step_limits = np.array([max_step_m, HARD_LIMITS[1]])
        self.hardware, self.reference, self.publish = hardware, reference, publish
        self.execute, self.gain = execute, gain
        self.speed, self.turn_rate = speed_mps, turn_rate_rps
        self.max_travel, self.max_yaw = max_travel_m, max_yaw_rad
        self.tolerance, self.max_iterations, self.timeout = tolerance_px, max_iterations, timeout_s
        self.clock, self.pause, self.cancelled, self.log = clock, pause, cancelled, log
        self.align = reference.matcher()
        self.origin = None
        self.deadline = None

    def posture_deviation(self):
        """Joints outside the 0.02 rad / 0.02 rad/s posture tolerance, as (offset, velocity)."""
        sample = getattr(self.hardware, "joints", None)
        if sample is None:
            return "no joint states received"
        positions, velocities = dict(zip(sample.name, sample.position)), dict(zip(sample.name, sample.velocity))
        deviation = {}
        for name, target in self.reference.joints.items():
            offset, velocity = positions.get(name, np.inf) - target, velocities.get(name, np.inf)
            if abs(offset) > .02 or abs(velocity) > .02:
                deviation[name] = (round(float(offset), 4), round(float(velocity), 4))
        return deviation

    def check(self):
        if self.cancelled():
            raise StopRefinement("cancelled")
        if self.clock() >= self.deadline:
            raise StopRefinement("timeout")

    def pose(self):
        pose = odometry_pose(self.hardware.odometry())
        if pose is None:
            raise StopRefinement("odometry_unavailable")
        return pose

    def check_travel(self, pose):
        forward, lateral, yaw = relative_pose(self.origin, pose)
        if np.hypot(forward, lateral) > self.max_travel or abs(yaw) > self.max_yaw:
            raise StopRefinement("travel_limit")

    def halt(self, duration=.5):
        if not self.execute:
            return
        end = self.clock() + duration
        while True:
            self.publish(0., 0.)
            if self.clock() >= end:
                return
            self.pause(.05)

    def observe(self):
        after = self.clock()
        self.hardware.wait_stopped(after, self.deadline)
        self.hardware.verify_posture(self.reference.joints, after, self.deadline)
        self.check()
        # Replies can take several hundred ms over a tunnel; the base is stopped, so retry.
        for attempt in range(3):
            try:
                rgb, _ = self.hardware.head_rgb(self.clock(), self.deadline)
                break
            except StopRefinement as stop:
                if stop.args[0] != "stale_image" or attempt == 2:
                    raise
                self.log("Camera reply timed out; retrying")
                self.check()
        image = preprocess(rgb)
        alignment = self.align(image)
        if not confident(alignment, self.reference):
            raise StopRefinement("low_visual_confidence")
        self.hardware.check_stationary_posture(self.reference.joints)
        return image, alignment.flow, self.pose()

    def drive(self, forward, yaw):
        """Drive one bounded step at low speed, closed on odometry."""
        start = self.pose()
        target = np.abs([forward, yaw])
        active = target > STEP_TOLERANCE
        if not active.any():
            return
        duration = max(abs(forward) / self.speed if active[0] else 0., abs(yaw) / self.turn_rate if active[1] else 0., .2)
        velocity = np.where(active, [forward, yaw], 0.) / duration
        end = min(self.deadline, self.clock() + 2 * duration + 1.)
        try:
            while True:
                self.check()
                pose = self.pose()
                self.check_travel(pose)
                progress = relative_pose(start, pose)[[0, 2]]
                # The base coasts about 0.3 s after the last command (3-4 mm at 1 cm/s on 2026-12-14).
                lead = np.maximum(np.minimum(.3 * np.abs(velocity), .5 * target), STEP_TOLERANCE)
                done = ~active | (progress * np.sign([forward, yaw]) >= target - lead)
                if done.all():
                    return
                if self.clock() > end:
                    raise StopRefinement("motion_timeout")
                command = np.where(done, 0., velocity)
                self.publish(float(command[0]), float(command[1]))
                self.pause(.05)
        finally:
            self.halt()

    def run(self):
        self.deadline = self.clock() + self.timeout
        result = dict(mode="execute" if self.execute else "dry_run", iterations=[],
                      reference_path=self.reference.source_path)
        frames = []
        jacobian = PRIOR_JACOBIAN.copy()
        previous = None
        best = np.inf
        try:
            self.check()
            self.hardware.wait_stopped(self.clock(), self.deadline)
            self.origin = self.pose()
            for iteration in range(self.max_iterations + 1):
                image, flow, pose = self.observe()
                frames.append(image)
                position = relative_pose(self.origin, pose)
                if previous is not None:
                    jacobian = broyden(jacobian, position[[0, 2]] - previous[0][[0, 2]], flow - previous[1])
                error = float(np.linalg.norm(flow))
                row = dict(iteration=iteration, flow_px=flow.tolist(), error_px=error,
                           offset_from_start=dict(forward_cm=100 * position[0], lateral_cm=100 * position[1],
                                                  yaw_deg=float(np.rad2deg(position[2]))),
                           jacobian_px_per_m_rad=jacobian.tolist())
                result["iterations"].append(row)
                if error <= self.tolerance:
                    raise StopRefinement("image_converged")
                if error > max(1.5 * best, best + 4.):
                    raise StopRefinement("diverged")
                best = min(best, error)
                if iteration == self.max_iterations:
                    raise StopRefinement("iteration_limit")
                step = np.clip(-self.gain * np.linalg.solve(jacobian, flow), -self.step_limits, self.step_limits)
                row["step"] = dict(forward_cm=100 * step[0], yaw_deg=float(np.rad2deg(step[1])))
                self.log(f"[{iteration}] error {error:5.2f} px (dx {flow[0]:+.2f}, dy {flow[1]:+.2f}) -> "
                         f"step {100 * step[0]:+.2f} cm, {np.rad2deg(step[1]):+.2f} deg")
                if not self.execute:
                    raise StopRefinement("dry_run_proposal")
                previous = (position, flow)
                self.drive(*step)
        except StopRefinement as stop:
            result["stop_reason"] = stop.args[0]
            if stop.args[0] == "reference_posture_unverified":
                result["posture_deviation_rad"] = self.posture_deviation()
                self.log(f"Joints off the reference posture: {result['posture_deviation_rad']}")
        except TimeoutError:
            result["stop_reason"] = "timeout"
        finally:
            self.halt()
        result["frames"] = frames
        return result


def save(output, reference, result):
    output.mkdir(parents=True, exist_ok=False)
    frames = result.pop("frames")
    for name, rgb in (("reference_rgb", reference.rgb), *(
            (name, frames[index]) for name, index in (("initial_rgb", 0), ("final_rgb", -1)) if frames)):
        cv2.imwrite(str(output / f"{name}.png"), np.ascontiguousarray(rgb[..., ::-1]))
    (output / "servo.json").write_text(json.dumps(result, indent=2, default=str))


def call_stream_control(node, service, state, timeout_s=3.):
    from rby1_msgs.srv import StateOnOff

    client = node.create_client(StateOnOff, service)
    if not client.wait_for_service(timeout_sec=timeout_s):
        raise RuntimeError(f"{service} is unavailable; is the RB-Y1 driver running?")
    future = client.call_async(StateOnOff.Request(state=state))
    end = monotonic() + timeout_s
    while not future.done() and monotonic() < end:
        sleep(.02)
    if not future.done():
        raise RuntimeError(f"{service} did not answer")
    reply = future.result()
    if not reply.success:
        raise RuntimeError(f"{service}: {reply.message}")
    return reply.message


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_reference_arguments(parser)
    add_camera_arguments(parser)
    parser.add_argument("--execute", action="store_true", help="Actually drive the base (supervised, e-stop ready)")
    parser.add_argument("--move-to-posture", action="store_true",
                        help="With --execute, first move head and torso to the reference posture over 2 s")
    parser.add_argument("--trajectory-action", default="/rby1/follow_joint_trajectory")
    parser.add_argument("--joint-topic", default="/rby1/joint_states")
    parser.add_argument("--odom-topic", default="/rby1/odom")
    parser.add_argument("--cmd-vel-topic", default="/rby1/cmd_vel")
    parser.add_argument("--stream-service", default="/rby1/stream_control")
    parser.add_argument("--tolerance-px", type=float, default=1.5)
    parser.add_argument("--speed-cm-s", type=float, default=1.)
    parser.add_argument("--turn-deg-s", type=float, default=1.)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--nav2-params", type=Path,
                        help="Nav2 params YAML; total travel is sized from its goal checker tolerances")
    limits.add_argument("--nav-tolerance", nargs=2, type=float, metavar=("XY_M", "YAW_RAD"),
                        help="Nav2 goal tolerances to size the total travel from")
    parser.add_argument("--tolerance-margin", type=float, default=1.5,
                        help="Total travel = margin x Nav2 tolerance (capped at 50 cm and 30 deg)")
    parser.add_argument("--max-travel-cm", type=float, help="Explicit total travel bound (default 6)")
    parser.add_argument("--max-yaw-deg", type=float, help="Explicit total yaw bound (default 10)")
    parser.add_argument("--max-step-cm", type=float, default=1., help="Forward step per iteration, at most 3")
    parser.add_argument("--max-iterations", type=int, default=40)
    args = parser.parse_args()
    if args.move_to_posture and not args.execute:
        parser.error("--move-to-posture moves the robot and requires --execute")
    if args.cube_color is None:
        parser.error("Live servoing tracks the cube; pass --cube-color")
    travel_m, yaw_rad = .06, np.deg2rad(10.)
    if args.nav2_params or args.nav_tolerance:
        tolerance = nav2_goal_tolerance(args.nav2_params) if args.nav2_params else args.nav_tolerance
        travel_m, yaw_rad = travel_limits(*tolerance, margin=args.tolerance_margin)
    if args.max_travel_cm is not None:
        travel_m = args.max_travel_cm / 100
    if args.max_yaw_deg is not None:
        yaw_rad = np.deg2rad(args.max_yaw_deg)
    print(f"Total travel limit {100 * travel_m:.1f} cm, {np.rad2deg(yaw_rad):.1f} deg")
    reference = load_cli_reference(args, parser)
    # RosObservations reads these; live servoing never waits for Nav2 or moves the head.
    args.goal_id, args.nav_timeout, args.head_action = None, 1., args.trajectory_action

    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("rby1_live_visual_servo")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_done, stopping = Event(), Event()

    def spin():
        while not spin_done.is_set():
            executor.spin_once(timeout_sec=.05)

    thread = Thread(target=spin)
    handlers = {sig: signal.signal(sig, lambda *_: stopping.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    camera = None
    publisher = node.create_publisher(Twist, args.cmd_vel_topic, 10)

    last_command = [-np.inf]
    keepalive = Event()

    def publish(forward, yaw):
        message = Twist()
        message.linear.x, message.angular.z = forward, yaw
        publisher.publish(message)
        last_command[0] = monotonic()

    def hold_still():
        # The driver drops stream control after 1 s without commands; hold zero velocity between steps.
        if keepalive.is_set() and monotonic() - last_command[0] > .1:
            publish(0., 0.)

    node.create_timer(.05, hold_still)
    stream_enabled = False
    try:
        if args.camera_zmq:
            camera = ZmqHeadCamera(args.camera_zmq, args.camera_stream, settle_s=.1, timeout_s=1.)
        hardware = RosObservations(rclpy, node, args, wait_tick=sleep, camera=camera)
        thread.start()
        if args.execute:
            message = call_stream_control(node, args.stream_service, True)
            stream_enabled = "already active" not in message
            keepalive.set()
            print(f"Stream control: {message}")
            if args.move_to_posture:
                # The zero-velocity keepalive holds the stream open during the trajectory.
                joints = {name: float(value) for name, value in reference.joints.items()}
                print(f"Moving head and torso to the reference posture: {joints}")
                hardware.command_head(joints, monotonic() + 10.)
                sleep(.5)
        servo = LiveServo(hardware, reference, publish, execute=args.execute,
                          speed_mps=args.speed_cm_s / 100, turn_rate_rps=np.deg2rad(args.turn_deg_s),
                          max_step_m=args.max_step_cm / 100,
                          max_travel_m=travel_m, max_yaw_rad=yaw_rad,
                          tolerance_px=args.tolerance_px, max_iterations=args.max_iterations,
                          cancelled=stopping.is_set)
        result = servo.run()
        output = experiment_root() / "VisualServoing" / f"live_{datetime.now():%Y%m%d_%H%M%S_%f}"
        save(output, reference, result)
        print(f"{result['stop_reason']} · {output}")
        if result["stop_reason"] not in ("image_converged", "dry_run_proposal"):
            raise SystemExit(1)
    finally:
        keepalive.clear()
        if args.execute:
            for _ in range(10):
                publish(0., 0.)
                sleep(.05)
        if stream_enabled:
            try:
                call_stream_control(node, args.stream_service, False)
            except RuntimeError as error:
                print(f"Warning: could not disable stream control: {error}")
        spin_done.set()
        if thread.is_alive():
            thread.join()
        if camera is not None:
            camera.close()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


if __name__ == "__main__":
    main()
