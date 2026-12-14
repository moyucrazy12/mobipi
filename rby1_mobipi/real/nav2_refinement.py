"""Attach visual refinement to the completion of an existing ROS 2 Nav2 goal.

Head RGB comes from a ROS Image topic (--camera-topic) or from the lab ZMQ
camera server (--camera-zmq). Joints and odometry always come from ROS.

An active guard factory takes (node, command_head) and returns an adapter for
the deployed motion authority. All deadlines use time.monotonic().

* acquire(deadline) verifies exclusive command ownership, the driver's EMO and
  health, and a working independent stop/watchdog. False grants no authority.
* stop(deadline) requests zero velocity through that authority.
* prepare_head(joints, deadline) checks the head sweep before calling command_head.
* clearance(forward_m, yaw_rad, deadline) checks the entire swept footprint,
  including rear coverage when reversing. Missing, stale, or unknown coverage
  is a denial.
* execute_checked(forward_m, yaw_rad, deadline) atomically rechecks the guard,
  monitors clearance and faults continuously, enforces physical bounds and the
  deadline independently of this process, and returns measured forward/yaw travel.
* release(deadline) relinquishes ownership after a verified stop.
* set_cancel_check(predicate) installs a cancellation check for bounded moves.

The factory must be passive until acquire returns True. Acquisition and
clearance return Python booleans. A failed operation must raise an exception.

The in-tree velocity relay and merged scan do not implement this contract.
"""

import argparse
from datetime import datetime
import importlib
import json
import signal
import sys
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from uuid import UUID

import numpy as np

from rby1_mobipi.paths import experiment_root
from rby1_mobipi.real.refinement import (
    StopRefinement, calibrate, add_reference_arguments, load_cli_reference, read_calibration, refine,
)


def rgb_image(msg):
    if msg.encoding not in ("rgb8", "bgr8") or min(msg.height, msg.width) <= 0:
        raise ValueError(f"Unsupported head image encoding or shape: {msg.encoding}")
    if msg.step < 3 * msg.width or len(msg.data) != msg.height * msg.step:
        raise ValueError("Malformed head image stride")
    frame = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)
    frame = frame[:, :3 * msg.width].reshape(msg.height, msg.width, 3)
    return frame if msg.encoding == "rgb8" else frame[..., ::-1]


def add_camera_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera-topic", help="Stamped RGB or BGR head Image topic")
    source.add_argument("--camera-zmq", metavar="HOST:PORT",
                        help="Lab ZMQ camera server used by the WBC policy runners, e.g. 192.168.50.100:5555")
    parser.add_argument("--camera-stream", default="head_rgb", help="Image key on the ZMQ camera server")


def camera_name(args):
    """Camera identity that calibrations are bound to."""
    return args.camera_topic or f"zmq://{args.camera_zmq}/{args.camera_stream}"


class ZmqHeadCamera:
    """Request head frames from the lab ZMQ camera server.

    The server answers {"type": "init"} with a pickled dict of uint8 RGB arrays
    and sends no acquisition time. A request is sent only once settle_s has
    passed since `after`, and the frame is stamped with the send time, so it
    was captured after `after` when the server lags by less than settle_s.
    """

    def __init__(self, address, stream, *, settle_s=.1, timeout_s=.3):
        import zmq

        self.zmq, self.address, self.stream = zmq, address, stream
        self.settle_s, self.timeout_s = settle_s, timeout_s
        self.context = zmq.Context()
        self.socket = None

    def connect(self):
        # A REQ socket cannot send again after a lost reply, so it is recreated.
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(self.zmq.REQ)
        self.socket.setsockopt(self.zmq.LINGER, 0)
        self.socket.connect(f"tcp://{self.address}")

    def head_rgb(self, after, deadline):
        start = max(monotonic(), after + self.settle_s)
        if start + self.timeout_s >= deadline:
            raise StopRefinement("stale_image")
        sleep(max(0., start - monotonic()))
        if self.socket is None:
            self.connect()
        sent = monotonic()
        self.socket.send_pyobj({"type": "init"})
        if not self.socket.poll(int(1000 * self.timeout_s)):
            self.connect()
            raise StopRefinement("stale_image")
        reply = self.socket.recv_pyobj()
        if not isinstance(reply, dict) or reply.get("type") == "error":
            raise ValueError(f"Camera server error: {reply.get('msg') if isinstance(reply, dict) else reply!r}")
        frame = reply.get(self.stream)
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 \
                or frame.shape[2] < 3 or min(frame.shape[:2]) <= 0:
            raise ValueError(f"Camera server has no uint8 HxWx3 {self.stream!r} image")
        return np.ascontiguousarray(frame[..., :3]), sent

    def close(self):
        if self.socket is not None:
            self.socket.close(linger=0)
            self.socket = None
        self.context.term()


def load_guard(spec, node, hardware):
    module, name = spec.split(":", maxsplit=1)
    guard = getattr(importlib.import_module(module), name)(node, hardware.command_head)
    for method in ("acquire", "clearance", "stop", "release", "execute_checked",
                   "prepare_head", "set_cancel_check"):
        if not callable(getattr(guard, method, None)):
            raise ValueError(f"Guard does not implement {method}")
    return guard


class RosObservations:
    """Read-only subscriptions to the running Nav2 and RB-Y1 stack."""

    def __init__(self, ros, node, args, *, wait_tick=None, camera=None):
        from action_msgs.msg import GoalStatus, GoalStatusArray
        from nav_msgs.msg import Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState

        self.ros, self.node = ros, node
        self.wait_tick = wait_tick or (lambda seconds: ros.spin_once(node, timeout_sec=seconds))
        self.goal_id = None if args.goal_id is None else args.goal_id.bytes
        self.success_code = GoalStatus.STATUS_SUCCEEDED
        self.terminal = {self.success_code, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED}
        self.nav_timeout = args.nav_timeout
        self.head_action = args.head_action
        self.nav_result = self.image = self.joints = self.odom = None
        self.camera = camera
        if self.camera is None and args.camera_topic is None:
            self.camera = ZmqHeadCamera(args.camera_zmq, args.camera_stream)
        if self.goal_id is not None:
            node.create_subscription(GoalStatusArray, f"{args.nav_action.rstrip('/')}/_action/status",
                                     self.status, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        topics = [(JointState, args.joint_topic, "joints"), (Odometry, args.odom_topic, "odom")]
        if self.camera is None:
            topics.append((Image, args.camera_topic, "image"))
        for kind, topic, name in topics:
            node.create_subscription(kind, topic, lambda msg, key=name: setattr(self, key, msg),
                                     qos_profile_sensor_data)

    def stamp(self, header):
        ros_stamp = header.sec + header.nanosec * 1e-9
        age = self.node.get_clock().now().nanoseconds * 1e-9 - ros_stamp
        if ros_stamp <= 0. or age < 0.:
            return -np.inf
        return monotonic() - age

    def status(self, message):
        for item in message.status_list:
            if bytes(item.goal_info.goal_id.uuid) != self.goal_id or item.status not in self.terminal:
                continue
            if monotonic() - self.stamp(item.goal_info.stamp) <= self.nav_timeout:
                self.nav_result = item.status

    def wait(self, get, deadline):
        while self.ros.ok() and monotonic() < deadline:
            value = get()
            if value is not None:
                return value
            self.wait_tick(min(.05, max(0., deadline - monotonic())))
        raise TimeoutError("ROS observation timed out")

    def wait_navigation(self, stopping=lambda: False):
        try:
            result = self.wait(lambda: False if stopping() else self.nav_result,
                               monotonic() + self.nav_timeout)
            return result == self.success_code
        except TimeoutError:
            return False

    def fresh(self, message, after):
        if message is None:
            return False
        stamp = self.stamp(message.header.stamp)
        return stamp > after and monotonic() - stamp <= .35

    @staticmethod
    def stationary(odom):
        twist = odom.twist.twist
        velocities = np.array([twist.linear.x, twist.linear.y, twist.angular.z])
        return np.all(np.abs(velocities) <= [.005, .005, .01])

    @staticmethod
    def at_posture(sample, joints):
        positions = dict(zip(sample.name, sample.position))
        velocities = dict(zip(sample.name, sample.velocity))
        return all(abs(positions.get(name, np.inf) - value) <= .02
                   and abs(velocities.get(name, np.inf)) <= .02 for name, value in joints.items())

    def check_stationary_posture(self, joints):
        odom, sample = self.odom, self.joints
        if not self.fresh(odom, -np.inf) or not self.stationary(odom):
            raise StopRefinement("base_stop_unverified")
        if not self.fresh(sample, -np.inf) or not self.at_posture(sample, joints):
            raise StopRefinement("reference_posture_unverified")

    def wait_stopped(self, after, deadline):
        first = None

        def motionless():
            nonlocal first
            odom = self.odom
            if not self.fresh(odom, after):
                first = None
                return None
            stamp = odom.header.stamp
            when = stamp.sec + stamp.nanosec * 1e-9
            if not self.stationary(odom):
                first = None
                return None
            if first is None:
                first = when
            return True if when - first >= .1 else None

        try:
            self.wait(motionless, deadline)
        except TimeoutError as error:
            raise StopRefinement("base_stop_unverified") from error

    def verify_posture(self, joints, after, deadline):
        def at_reference():
            sample = self.joints
            if not self.fresh(sample, after):
                return None
            if self.at_posture(sample, joints):
                return True
            return None

        try:
            self.wait(at_reference, min(deadline, monotonic() + 2.))
        except TimeoutError as error:
            raise StopRefinement("reference_posture_unverified") from error

    def head_rgb(self, after, deadline):
        if getattr(self, "camera", None) is not None:
            return self.camera.head_rgb(after, min(deadline, monotonic() + 1. + self.camera.timeout_s))

        def fresh_image():
            image = self.image
            return image if self.fresh(image, after) else None

        try:
            message = self.wait(fresh_image, min(deadline, monotonic() + 1.))
        except TimeoutError as error:
            raise StopRefinement("stale_image") from error
        return rgb_image(message), self.stamp(message.header.stamp)

    def odometry(self):
        odom = self.odom
        if not self.fresh(odom, -np.inf):
            return None
        pose = odom.pose.pose
        return dict(frame=odom.header.frame_id, xy_m=[pose.position.x, pose.position.y],
                    quaternion_xyzw=[pose.orientation.x, pose.orientation.y,
                                     pose.orientation.z, pose.orientation.w])

    def command_head(self, joints, deadline):
        """Call the RB-Y1 driver's head-only trajectory action after guard approval."""
        from action_msgs.msg import GoalStatus
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from trajectory_msgs.msg import JointTrajectoryPoint

        client = ActionClient(self.node, FollowJointTrajectory, self.head_action)
        if not client.server_is_ready() and not client.wait_for_server(
                timeout_sec=max(0., min(.5, deadline - monotonic()))):
            raise StopRefinement("head_action_unavailable")
        # Settle within the same interval reserved for subsequent read-back.
        if monotonic() + 2. >= deadline:
            raise TimeoutError("Head action deadline")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(joints)
        point = JointTrajectoryPoint(positions=list(joints.values()))
        point.time_from_start.sec = 2
        goal.trajectory.points = [point]
        sending = client.send_goal_async(goal)
        try:
            handle = self.wait(lambda: sending.result() if sending.done() else None, deadline)
        except TimeoutError:
            def cancel_late(future):
                late = future.result()
                if late.accepted:
                    late.cancel_goal_async()

            sending.add_done_callback(cancel_late)
            raise
        if not handle.accepted:
            raise StopRefinement("head_action_rejected")
        pending = handle.get_result_async()
        try:
            reply = self.wait(lambda: pending.result() if pending.done() else None, deadline)
        except TimeoutError:
            handle.cancel_goal_async()
            raise
        if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code:
            raise StopRefinement("head_action_failed")


def main():
    if sys.argv[1:2] == ["sdk-sim"]:
        from rby1_mobipi.real.sdk_sim_replay import main as replay_sim

        return replay_sim(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use sdk-sim --help to replay a proposal in Docker.")
    add_reference_arguments(parser)
    add_camera_arguments(parser)
    parser.add_argument("--fit-probes", type=Path, help="Fit supervised hardware samples offline")
    parser.add_argument("--calibration", type=Path)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--goal-id", type=UUID, help="UUID of the existing NavigateToPose goal")
    start.add_argument("--manual-start", action="store_true", help="Compare at the current stationary pose")
    parser.add_argument("--nav-action", default="/navigate_to_pose")
    parser.add_argument("--joint-topic", default="/rby1/joint_states")
    parser.add_argument("--odom-topic", default="/rby1/odom")
    parser.add_argument("--head-action", default="/rby1/follow_joint_trajectory")
    parser.add_argument("--nav-timeout", type=float, default=120.)
    parser.add_argument("--mode", choices=("dry_run", "active"), default="dry_run")
    parser.add_argument("--guard", help="Deployed guarded RB-Y1 backend factory as module:function")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--max-translation-m", type=float, default=.01)
    args = parser.parse_args()
    if args.fit_probes and (args.mode != "dry_run" or not args.calibration):
        parser.error("--fit-probes requires a new --calibration path and runs offline")
    if not args.fit_probes and args.goal_id is None and not args.manual_start:
        parser.error("Provide --goal-id for navigation or --manual-start for a stationary robot")
    if args.fit_probes and (args.manual_start or args.goal_id is not None):
        parser.error("--fit-probes runs offline and cannot use a live start")
    if args.mode == "active" and not (args.guard and args.calibration):
        parser.error("Active mode requires measured --calibration and a deployed --guard")
    if args.mode == "dry_run" and args.guard:
        parser.error("Dry-run does not load a motion backend")
    if not np.isfinite(args.nav_timeout) or args.nav_timeout <= 0:
        parser.error("--nav-timeout must be finite and positive")

    reference = load_cli_reference(args, parser)
    if args.fit_probes:
        result = calibrate(reference, camera_name(args), args.fit_probes)
        with args.calibration.open("x") as stream:
            json.dump(result, stream, indent=2)
        return
    jacobian = read_calibration(args.calibration, reference, camera_name(args)) if args.calibration else None

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("rby1_navigation_refinement")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_done = Event()

    def spin_observations():
        while not spin_done.is_set():
            executor.spin_once(timeout_sec=.05)

    thread = Thread(target=spin_observations)
    stopping = Event()
    handlers = {sig: signal.signal(sig, lambda *_: stopping.set())
                for sig in (signal.SIGINT, signal.SIGTERM)}
    hardware = None
    try:
        hardware = RosObservations(rclpy, node, args, wait_tick=sleep)
        thread.start()
        motion = None
        if args.mode == "active":
            motion = load_guard(args.guard, node, hardware)
            motion.set_cancel_check(stopping.is_set)
        arrived = not args.manual_start and hardware.wait_navigation(stopping.is_set)
        output = experiment_root() / "VisualServoing" / f"real_{datetime.now():%Y%m%d_%H%M%S_%f}"
        result = refine(arrived, hardware, reference, jacobian, output, motion=motion,
                        steps=args.steps, translation_m=args.max_translation_m,
                        manual_start=args.manual_start, cancel_requested=stopping.is_set)
        if result["iterations"]:
            error = result["iterations"][-1]["image_error_px"]
            if error is not None:
                print(f"Image error {error:.2f} px")
        if result["stop_reason"] == "dry_run_proposal":
            forward, yaw = result["iterations"][0]["proposed_forward_m_yaw_rad"]
            print(f"Proposed forward {100 * forward:+.2f} cm, yaw {np.rad2deg(yaw):+.2f} deg "
                  "(clearance unchecked)")
        print(f"{result['stop_reason']} · {output}")
        if result["stop_reason"] not in ("image_converged", "dry_run_proposal"):
            raise SystemExit(1)
    finally:
        stopping.set()
        spin_done.set()
        if thread.is_alive():
            thread.join()
        executor.shutdown()
        if hardware is not None and hardware.camera is not None:
            hardware.camera.close()
        node.destroy_node()
        rclpy.try_shutdown()
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


if __name__ == "__main__":
    main()
