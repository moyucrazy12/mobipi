"""Serve post-navigation refinement to the lab pipeline through a ROS 2 action."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import signal
from threading import Event, Lock
from time import sleep
from uuid import uuid4

from rby1_mobipi.paths import experiment_root
from rby1_mobipi.real.nav2_refinement import RosObservations, add_camera_arguments, camera_name, load_guard
from rby1_mobipi.real.refinement import MOTION_FAULTS, add_reference_arguments, load_cli_reference, read_calibration, refine


def result_status(active, stop_reason, cancelled):
    """Return a ROS terminal state and the separate policy handoff gate."""
    if stop_reason in MOTION_FAULTS:
        return "abort", False
    if cancelled:
        return "canceled", False
    if active:
        return ("succeed", True) if stop_reason == "image_converged" else ("abort", False)
    completed = stop_reason in ("image_converged", "dry_run_proposal", "hardware_calibration_required")
    return ("succeed" if completed else "abort"), False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-name", default="/rby1/refine_navigation")
    add_camera_arguments(parser)
    parser.add_argument("--joint-topic", default="/rby1/joint_states")
    parser.add_argument("--odom-topic", default="/rby1/odom")
    parser.add_argument("--head-action", default="/rby1/follow_joint_trajectory")
    add_reference_arguments(parser)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--guard", help="Explicitly enable active goals with a deployed module:factory")
    parser.set_defaults(goal_id=None, nav_timeout=120.)
    args = parser.parse_args()
    if args.guard and not args.calibration:
        parser.error("--guard requires a hardware --calibration")
    reference = load_cli_reference(args, parser)
    jacobian = read_calibration(args.calibration, reference, camera_name(args)) if args.calibration else None

    import rclpy
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    from rby1_mobipi_interfaces.action import RefineNavigation

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("rby1_refinement_action")
    executor = SingleThreadedExecutor()
    worker = ThreadPoolExecutor(max_workers=1)
    server = None
    stopping = Event()
    handlers = {sig: signal.signal(sig, lambda *_: stopping.set())
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        # The executor services sensor subscriptions while the goal waits for a new frame.
        hardware = RosObservations(rclpy, node, args, wait_tick=sleep)
        motion = load_guard(args.guard, node, hardware) if args.guard else None
        busy = Lock()
        stop_fault = False

        def accept(request):
            if not busy.acquire(blocking=False):
                return GoalResponse.REJECT
            if stopping.is_set() or (request.execute_motion and (motion is None or stop_fault)):
                busy.release()
                return GoalResponse.REJECT
            return GoalResponse.ACCEPT

        def run_goal(handle):
            nonlocal stop_fault
            active = handle.request.execute_motion
            reply = RefineNavigation.Result()
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
            folder = experiment_root() / "VisualServoing" / f"action_{stamp}_{uuid4().hex[:8]}"

            def cancelled():
                return stopping.is_set() or handle.is_cancel_requested

            def feedback(row):
                update = RefineNavigation.Feedback()
                update.observations = row["iteration"] + 1
                update.image_error_px = row["image_error_px"] if row["image_error_px"] is not None else -1.
                handle.publish_feedback(update)

            try:
                if active:
                    # The backend must use this during motion and stop promptly when it becomes true.
                    motion.set_cancel_check(cancelled)
                data = refine(True, hardware, reference, jacobian, folder,
                              motion=motion if active else None, cancel_requested=cancelled,
                              observe=feedback)
                reply.stop_reason = data["stop_reason"]
            except Exception as error:
                node.get_logger().error(f"Refinement failed ({type(error).__name__})")
                reply.stop_reason = "refinement_error"
                if active:
                    stop_fault = True
            if folder.is_dir():
                reply.diagnostics_dir = str(folder)
            if reply.stop_reason in MOTION_FAULTS:
                stop_fault = True
            if stopping.is_set() and reply.stop_reason not in MOTION_FAULTS:
                reply.stop_reason = "shutdown"
            state, reply.policy_ready = result_status(active, reply.stop_reason, handle.is_cancel_requested)
            getattr(handle, state)()
            return reply

        async def execute(handle):
            # Keep ROS spinning for telemetry, head actions and cancellation during a trial.
            finished = executor.create_future()

            def work():
                try:
                    finished.set_result(run_goal(handle))
                except Exception as error:
                    finished.set_exception(error)

            try:
                worker.submit(work)
                return await finished
            finally:
                busy.release()

        server = ActionServer(node, RefineNavigation, args.action_name, execute,
                              callback_group=ReentrantCallbackGroup(), goal_callback=accept,
                              cancel_callback=lambda _handle: CancelResponse.ACCEPT)
        executor.add_node(node)
        while not stopping.is_set() or busy.locked():
            executor.spin_once(timeout_sec=.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        stopping.set()
        worker.shutdown()
        executor.shutdown()
        if server is not None:
            server.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
        for sig, previous in handlers.items():
            signal.signal(sig, previous)


if __name__ == "__main__":
    main()
