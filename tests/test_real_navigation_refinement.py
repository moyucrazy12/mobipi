import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from rby1_mobipi.real.nav2_refinement import RosObservations, ZmqHeadCamera, camera_name, load_guard, rgb_image
from rby1_mobipi.real.refinement_action import result_status
from rby1_mobipi.real.cube_detection import CubeColorDetector
from rby1_mobipi.real.refinement import (
    HEAD, TORSO, Reference, StopRefinement, calibrate, load_reference, read_calibration, refine,
    select_cube_reference,
)


class RefinementTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "diagnostics"
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        self.reference = Reference(image, dict.fromkeys(HEAD + TORSO, 0.), (20, 20, 184, 184))
        self.current = cv2.warpAffine(image, np.float32([[1, 0, 5], [0, 1, 4]]), (224, 224))
        self.jacobian = np.zeros((10, 2))
        self.jacobian[::2, 0] = 550.
        self.jacobian[1::2, 1] = 350.
        self.now = 10.
        self.hardware = Mock(spec=["wait_stopped", "verify_posture", "check_stationary_posture",
                                   "head_rgb", "odometry"])
        self.hardware.head_rgb.side_effect = lambda *args: self.next_frame(self.current)
        self.hardware.odometry.return_value = {"frame": "odom"}
        self.motion = Mock()
        self.motion.acquire.return_value = True
        self.motion.clearance.return_value = True
        self.motion.execute_checked.side_effect = lambda x, yaw, deadline: [x, yaw]

    def next_frame(self, img):
        self.now += .05
        return img, self.now

    def run_refinement(self, arrived=True, **kwargs):
        return refine(arrived, self.hardware, self.reference, self.jacobian,
                      self.output, clock=lambda: self.now, **kwargs)

    @staticmethod
    def cube_image(dx=0, dy=0, background=80):
        image = np.full((224, 224, 3), background, dtype=np.uint8)
        image[100 + dy:112 + dy, 103 + dx:115 + dx] = (230, 190, 15)
        return image

    def use_cube_reference(self):
        self.reference = Reference(self.cube_image(), self.reference.joints, self.reference.roi, (109, 106))
        self.jacobian = np.diag([400., 400.])

    def test_auto_cube_uses_training_only_and_finds_shifted_live_box(self):
        source = self.output.parent
        references = []
        # Distinct demonstration setups. The chosen exemplar must retain its own posture and exact box.
        lookup = {60: (70, 120), 100: (101, 100), 120: (145, 91), 170: (184, 155)}
        for marker in (60, 100, 120):
            path = source / f"demo_{marker}.npz"
            np.savez(path, rgb=np.full((224, 224, 3), marker, dtype=np.uint8),
                     joint_names=HEAD + TORSO, joint_pos=np.full(8, marker / 100))
            references.append(path)

        def detect(rgb):
            x, y = lookup[int(rgb[0, 0, 0])]
            return [dict(bbox_xywh=[x - 5, y - 5, 10, 10], center_xy_px=[x, y])]

        detect.key = ("test_model", "cube")
        self.reference = select_cube_reference(references, detect)
        self.assertEqual(self.reference.source_path, str(references[1]))
        self.assertEqual(self.reference.joints["head_0"], 1.)
        self.jacobian = np.diag([400., 400.])
        self.current = np.full((224, 224, 3), 170, dtype=np.uint8)
        result = self.run_refinement()
        self.assertEqual(result["stop_reason"], "dry_run_proposal")
        self.assertEqual(result["iterations"][0]["center_displacement_px"], [83., 55.])
        self.assertTrue((self.output / "cube_reference_and_live.png").is_file())
        self.motion.assert_not_called()

    def test_full_frame_color_detector_handles_shift_and_ambiguity(self):
        image = np.full((224, 224, 3), 140, dtype=np.uint8)
        green = (45, 170, 105)
        image[140:148, 180:186] = green
        detector = CubeColorDetector("green")
        self.assertEqual([box["center_xy_px"] for box in detector(image)], [[182.5, 143.5]])
        image[16:25, 30:38] = green
        self.assertEqual(len(detector(image)), 2)
        self.assertEqual(CubeColorDetector("yellow")(image), [])

    def test_cube_dry_run_ignores_background_and_reports_cube_offset(self):
        self.use_cube_reference()
        self.current = self.cube_image(5, -4, background=160)
        result = self.run_refinement(arrived=False, manual_start=True)
        self.assertEqual(result["stop_reason"], "dry_run_proposal")
        self.assertEqual(result["iterations"][0]["center_displacement_px"], [5., -4.])
        self.assertGreater(len(result["motion_preview"]["steps"]), 0)
        self.assertLessEqual(len(result["motion_preview"]["steps"]), 3)
        self.assertTrue((self.output / "cube_reference_and_live.png").exists())
        self.motion.assert_not_called()

    def test_cube_does_not_match_missing_or_ambiguous_objects(self):
        self.use_cube_reference()
        align = self.reference.matcher()
        image = self.cube_image(background=160)
        self.assertEqual(align(image).error_px, 0)
        self.assertEqual(align(np.full_like(image, 160)).status, "cube_missing")
        image[120:132, 124:136] = (230, 190, 15)
        self.assertEqual(align(image).status, "cube_ambiguous")
        self.current = image
        self.assertEqual(self.run_refinement()["stop_reason"], "low_visual_confidence")

    def test_cube_calibration_uses_centroid_and_is_separate_from_scene_calibration(self):
        self.use_cube_reference()
        base = self.output.parent
        cv2.imwrite(str(base / "before.png"), self.cube_image()[..., ::-1])
        samples = []
        for i, (dx, dy, forward, yaw) in enumerate((
                (4, 0, .01, 0.), (-4, 0, -.01, 0.), (0, 4, 0., .01), (0, -4, 0., -.01))):
            name = f"after{i}.png"
            cv2.imwrite(str(base / name), self.cube_image(dx, dy, background=140)[..., ::-1])
            samples.append(dict(before="before.png", after=name, forward_m=forward, yaw_rad=yaw))
        probes = base / "probes.json"
        probes.write_text(json.dumps(samples))
        calibration = base / "calibration.json"
        calibration.write_text(json.dumps(calibrate(self.reference, "/head", probes)))
        np.testing.assert_allclose(read_calibration(calibration, self.reference, "/head"), self.jacobian)
        scene = Reference(self.reference.rgb, self.reference.joints, self.reference.roi)
        with self.assertRaisesRegex(ValueError, "does not match"):
            read_calibration(calibration, scene, "/head")

    def test_dry_run_is_read_only_and_bounds_correction(self):
        result = self.run_refinement(translation_m=.003)
        self.assertEqual(result["stop_reason"], "dry_run_proposal")
        proposal = result["iterations"][0]["proposed_forward_m_yaw_rad"]
        self.assertLessEqual(abs(proposal[0]), .003)
        self.assertEqual([x[0] for x in self.hardware.mock_calls],
                         ["wait_stopped", "verify_posture", "head_rgb", "odometry", "check_stationary_posture"])
        self.assertTrue((self.output / "reference_initial_final.png").exists())

    def test_manual_start_previews_bounded_steps_without_a_nav_goal(self):
        result = self.run_refinement(arrived=False, manual_start=True, translation_m=.003)
        self.assertEqual(result["stop_reason"], "dry_run_proposal")
        preview = result["motion_preview"]
        self.assertFalse(preview["executed"])
        self.assertEqual(preview["clearance"], "unchecked")
        self.assertGreaterEqual(len(preview["steps"]), 1)
        self.assertLessEqual(len(preview["steps"]), 3)
        self.assertTrue(all(abs(step["forward_cm"]) <= .3 for step in preview["steps"]))
        self.hardware.head_rgb.assert_called_once()

    def test_manual_active_cube_reobserves_without_moving_head(self):
        self.use_cube_reference()
        frames = iter([self.cube_image(3, -2), self.reference.rgb])
        self.hardware.head_rgb.side_effect = lambda *args: self.next_frame(next(frames))
        result = self.run_refinement(arrived=False, manual_start=True, motion=self.motion)
        self.assertEqual(result["stop_reason"], "image_converged")
        self.motion.prepare_head.assert_not_called()
        self.motion.execute_checked.assert_called_once()
        self.assertEqual(self.hardware.head_rgb.call_count, 2)

    def test_active_without_calibration_cannot_acquire_even_if_aligned(self):
        self.jacobian = None
        self.current = self.reference.rgb
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "hardware_calibration_required")
        self.assertEqual(self.motion.mock_calls, [])

    def test_base_or_posture_change_during_clearance_blocks_dispatch(self):
        self.hardware.check_stationary_posture.side_effect = [None, StopRefinement("base_stop_unverified")]
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "base_stop_unverified")
        self.motion.execute_checked.assert_not_called()

    def test_slow_matching_cannot_declare_convergence_on_an_expired_image(self):
        self.current = self.reference.rgb
        def delayed_feedback(_row):
            self.now += .5
        self.assertEqual(self.run_refinement(observe=delayed_feedback)["stop_reason"], "stale_image")

    def test_negative_or_nonfinite_guard_verdict_cannot_grant_authority(self):
        self.motion.acquire.return_value = -1
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "guard_unavailable")
        self.assertEqual(len(self.motion.mock_calls), 1)

    def test_unknown_clearance_cannot_dispatch(self):
        self.motion.clearance.return_value = float("nan")
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "unsafe_movement")
        self.motion.execute_checked.assert_not_called()

    def test_auto_cube_rejects_implausible_jump_to_target(self):
        image = np.full((224, 224, 3), 140, dtype=np.uint8)
        image[140:148, 180:186] = (45, 170, 105)
        detector = CubeColorDetector("green")
        self.reference = Reference(image, self.reference.joints, (0, 0, 224, 224),
                                   detector=detector, cube_target=detector(image)[0])
        self.jacobian = np.diag([400., 400.])
        frames = iter([np.roll(image, 20, axis=1), image])
        self.hardware.head_rgb.side_effect = lambda *args: self.next_frame(next(frames))
        result = self.run_refinement(motion=self.motion, manual_start=True)
        self.assertEqual(result["stop_reason"], "cube_motion_inconsistent")
        self.assertEqual(result["iterations"][-1]["image_error_px"], 0.)
        self.motion.execute_checked.assert_called_once()

    def test_ros_state_recheck_requires_fresh_stopped_base_and_matching_posture(self):
        obs = object.__new__(RosObservations)
        v = SimpleNamespace(x=0., y=0., z=0.)
        obs.odom = SimpleNamespace(twist=SimpleNamespace(twist=SimpleNamespace(linear=v, angular=v)))
        obs.joints = SimpleNamespace(name=["head_1"], position=[.4], velocity=[0.])
        obs.fresh = lambda sample, after: sample is not None
        obs.check_stationary_posture({"head_1": .4})
        v.x = .015
        with self.assertRaisesRegex(StopRefinement, "base_stop_unverified"):
            obs.check_stationary_posture({"head_1": .4})
        v.x = 0.
        obs.joints.velocity = []
        with self.assertRaisesRegex(StopRefinement, "reference_posture_unverified"):
            obs.check_stationary_posture({"head_1": .4})
        obs.fresh = lambda sample, after: False
        with self.assertRaisesRegex(StopRefinement, "base_stop_unverified"):
            obs.check_stationary_posture({"head_1": .4})

    def test_guard_contract_checked_before_authority(self):
        incomplete = Mock(spec=["acquire"])
        with patch("rby1_mobipi.real.nav2_refinement.importlib.import_module",
                   return_value=SimpleNamespace(factory=lambda *_: incomplete)):
            with self.assertRaisesRegex(ValueError, "clearance"):
                load_guard("lab:factory", None, SimpleNamespace(command_head=None))
        incomplete.acquire.assert_not_called()

    def test_action_policy_gate_requires_active_convergence(self):
        self.assertEqual(result_status(False, "image_converged", False), ("succeed", False))
        self.assertEqual(result_status(False, "hardware_calibration_required", False), ("succeed", False))
        self.assertEqual(result_status(True, "image_converged", False), ("succeed", True))
        self.assertEqual(result_status(True, "iteration_limit", False), ("abort", False))
        self.assertEqual(result_status(True, "image_converged", True), ("canceled", False))
        self.assertEqual(result_status(True, "stop_unverified", True), ("abort", False))
        self.assertEqual(result_status(True, "motion_out_of_bounds", True), ("abort", False))

    def test_cancellation_between_observation_and_motion_stops_and_releases(self):
        cancelled = False

        def observe(_row):
            nonlocal cancelled
            cancelled = True

        result = self.run_refinement(motion=self.motion, cancel_requested=lambda: cancelled,
                                     observe=observe)
        self.assertEqual(result["stop_reason"], "cancelled")
        self.motion.execute_checked.assert_not_called()
        self.assertEqual(self.motion.stop.call_count, 2)
        self.motion.release.assert_called_once()

    def test_standalone_reference_image_with_joint_record(self):
        image = self.output.parent / "reference.png"
        joints = self.output.parent / "joints.json"
        self.assertTrue(cv2.imwrite(str(image), self.reference.rgb[..., ::-1]))
        joints.write_text(json.dumps(self.reference.joints))
        loaded = load_reference(image, self.reference.roi, image_joints=joints)
        self.assertEqual(loaded.key, self.reference.key)

    def test_stale_frame(self):
        self.hardware.head_rgb.return_value = self.current, 9.0
        self.hardware.head_rgb.side_effect = None
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "stale_image")
        self.motion.execute_checked.assert_not_called()
        self.motion.release.assert_called_once()

    def test_low_confidence(self):
        self.current[:] = 0
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "low_visual_confidence")
        self.motion.execute_checked.assert_not_called()

    def test_navigation_failure_prevents_all_hardware_calls(self):
        result = self.run_refinement(arrived=False, motion=self.motion)
        self.assertEqual(result["stop_reason"], "navigation_failed")
        self.assertEqual(self.hardware.mock_calls, [])
        self.assertEqual(self.motion.mock_calls, [])

    def test_negative_motion_denied_before_execution(self):
        self.motion.clearance.return_value = False
        result = self.run_refinement(motion=self.motion)
        self.assertEqual(result["stop_reason"], "unsafe_movement")
        self.assertLess(self.motion.clearance.call_args.args[0], 0.)
        self.motion.execute_checked.assert_not_called()
        self.assertEqual(self.motion.stop.call_count, 2)
        self.motion.release.assert_called_once()

    def test_timeout_triggers_stop_and_no_automatic_reverse(self):
        self.motion.execute_checked.side_effect = TimeoutError
        result = self.run_refinement(motion=self.motion)
        self.assertEqual(result["stop_reason"], "motion_unverified")
        self.assertEqual(result["motion_error"], "TimeoutError")
        self.assertFalse(result["final_rgb_available"])
        self.assertFalse((self.output / "final_rgb.png").exists())
        self.motion.execute_checked.assert_called_once()
        self.assertEqual(self.motion.stop.call_count, 2)
        self.motion.release.assert_called_once()

    def test_stop_failure_keeps_motion_owner(self):
        self.motion.stop.side_effect = [None, RuntimeError("watchdog offline")]
        self.motion.clearance.return_value = False
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "stop_unverified")
        self.motion.release.assert_not_called()

    def test_active_one_bounded_correction_then_fresh_image(self):
        frames = iter([self.current, self.reference.rgb])
        self.hardware.head_rgb.side_effect = lambda *args: self.next_frame(next(frames))
        result = self.run_refinement(motion=self.motion)
        self.assertEqual(result["stop_reason"], "image_converged")
        self.motion.execute_checked.assert_called_once()
        self.assertEqual(len(result["iterations"]), 2)
        self.assertEqual(result["iterations"][0]["proposed_forward_m_yaw_rad"],
                         result["iterations"][0]["executed_forward_m_yaw_rad"])

    def test_unavailable_guard_refuses_head_or_base(self):
        self.motion.acquire.return_value = False
        self.assertEqual(self.run_refinement(motion=self.motion)["stop_reason"], "guard_unavailable")
        self.assertEqual(self.motion.mock_calls, [call.acquire(22.)])

    def test_bgr_camera_respects_row_padding(self):
        message = SimpleNamespace(encoding="bgr8", height=1, width=2, step=8,
                                  data=bytes([1, 2, 3, 4, 5, 6, 99, 99]))
        np.testing.assert_array_equal(rgb_image(message), [[[3, 2, 1], [6, 5, 4]]])

    def test_head_capture_returns_the_same_message_it_checked(self):
        image = SimpleNamespace(encoding="rgb8", width=1, height=1, step=3,
                                data=b"\x01\x02\x03", header=SimpleNamespace(stamp=2))
        stale = SimpleNamespace(**vars(image))
        stale.header = SimpleNamespace(stamp=1)

        class Observations(RosObservations):
            @property
            def image(self):
                return next(self.messages)

        ros = object.__new__(Observations)
        ros.messages = iter([image, stale])
        ros.fresh = lambda msg, after: msg.header.stamp > after
        ros.stamp = lambda stamp: stamp
        ros.wait = lambda get, deadline: get()
        rgb, stamp = ros.head_rgb(1, 3)
        self.assertEqual(stamp, 2)
        np.testing.assert_array_equal(rgb, [[[1, 2, 3]]])

    def test_image_write_failure_publishes_failure_diagnostics(self):
        self.hardware.head_rgb.side_effect = lambda *args: self.next_frame(self.reference.rgb)
        with patch("rby1_mobipi.real.refinement.save_diagnostics", side_effect=OSError):
            result = self.run_refinement(motion=self.motion)
        self.assertEqual(result["stop_reason"], "diagnostics_error")
        self.assertFalse(result["final_rgb_available"])
        self.assertEqual(json.loads((self.output / "refinement.json").read_text()), result)
        self.motion.release.assert_called_once()

    def test_supervised_calibration_binds_reference_and_camera(self):
        folder = self.output.parent
        image = self.reference.rgb
        cv2.imwrite(str(folder / "before.png"), image[..., ::-1])
        samples = []
        for i, (x, y) in enumerate(((5, 0), (-5, 0), (0, 5), (0, -5))):
            moved = cv2.warpAffine(image, np.float32([[1, 0, x], [0, 1, y]]), (224, 224))
            after = f"after{i}.png"
            cv2.imwrite(str(folder / after), moved[..., ::-1])
            samples.append(dict(before="before.png", after=after, forward_m=x * .001, yaw_rad=y * .005))
        probes = folder / "probes.json"
        probes.write_text(json.dumps(samples))
        calibration = folder / "calibration.json"
        calibration.write_text(json.dumps(calibrate(self.reference, "/head/image", probes)))
        fit = read_calibration(calibration, self.reference, "/head/image")
        self.assertAlmostEqual(np.mean(fit[::2, 0]), 1000., delta=30.)
        self.assertAlmostEqual(np.mean(fit[1::2, 1]), 200., delta=6.)
        with self.assertRaises(ValueError):
            read_calibration(calibration, self.reference, "/other/image")
        incomplete = json.loads(calibration.read_text())
        del incomplete["fit_rmse_px"]
        calibration.write_text(json.dumps(incomplete))
        with self.assertRaisesRegex(ValueError, "fit statistics"):
            read_calibration(calibration, self.reference, "/head/image")
        for i, sample in enumerate(samples):
            sign = 1 if i % 2 == 0 else -1
            sample.update(forward_m=sign * .005, yaw_rad=sign * (.01 + i * 1e-8))
        probes.write_text(json.dumps(samples))
        with self.assertRaisesRegex(ValueError, "independent"):
            calibrate(self.reference, "/head/image", probes)

    def test_nav2_ignores_other_goal_and_expired_success(self):
        ros = object.__new__(RosObservations)
        ros.goal_id = b"mine"
        ros.terminal = {4, 5, 6}
        ros.nav_timeout = 10
        ros.nav_result = None
        goal = SimpleNamespace(goal_id=SimpleNamespace(uuid=b"other"), stamp=None)
        message = SimpleNamespace(status_list=[SimpleNamespace(goal_info=goal, status=4)])
        ros.stamp = lambda stamp: 0.
        ros.status(message)
        self.assertIsNone(ros.nav_result)
        goal.goal_id.uuid = b"mine"
        ros.status(message)
        self.assertIsNone(ros.nav_result)
        from time import monotonic
        ros.stamp = lambda stamp: monotonic()
        ros.status(message)
        self.assertEqual(ros.nav_result, 4)


class ZmqHeadCameraTest(unittest.TestCase):
    def serve(self, replies):
        import threading
        import zmq

        context = zmq.Context.instance()
        server = context.socket(zmq.REP)
        port = server.bind_to_random_port("tcp://127.0.0.1")
        requests = []

        def answer():
            for reply in replies:
                requests.append(server.recv_pyobj())
                server.send_pyobj(reply)
            server.close(linger=0)

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2.)
        return f"127.0.0.1:{port}", requests

    def test_frame_is_requested_after_settling_and_stamped_at_request(self):
        from time import monotonic

        frame = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
        address, requests = self.serve([dict(head_rgb=frame, wrist_rgb=frame)])
        camera = ZmqHeadCamera(address, "head_rgb", timeout_s=2.)
        self.addCleanup(camera.close)
        after = monotonic()
        rgb, stamp = camera.head_rgb(after, after + 5.)
        self.assertGreaterEqual(stamp, after + camera.settle_s)
        np.testing.assert_array_equal(rgb, frame[..., :3])
        self.assertEqual(requests, [{"type": "init"}])

    def test_missing_stream_and_server_errors_are_rejected(self):
        from time import monotonic

        address, _ = self.serve([dict(wrist_rgb=np.zeros((2, 2, 3), np.uint8)), dict(type="error", msg="no camera")])
        camera = ZmqHeadCamera(address, "head_rgb", settle_s=0., timeout_s=2.)
        self.addCleanup(camera.close)
        with self.assertRaisesRegex(ValueError, "head_rgb"):
            camera.head_rgb(monotonic(), monotonic() + 5.)
        with self.assertRaisesRegex(ValueError, "no camera"):
            camera.head_rgb(monotonic(), monotonic() + 5.)

    def test_unanswered_request_is_a_stale_image_and_socket_recovers(self):
        import threading
        from time import monotonic
        import zmq

        server = zmq.Context.instance().socket(zmq.REP)
        port = server.bind_to_random_port("tcp://127.0.0.1")
        self.addCleanup(server.close, 0)
        camera = ZmqHeadCamera(f"127.0.0.1:{port}", "head_rgb", settle_s=0., timeout_s=.2)
        self.addCleanup(camera.close)
        with self.assertRaises(StopRefinement) as stop:
            camera.head_rgb(monotonic(), monotonic() + 5.)
        self.assertEqual(stop.exception.args[0], "stale_image")

        def late_then_fresh():
            server.recv_pyobj()
            server.send_pyobj({})  # Reply to the abandoned request.
            server.recv_pyobj()
            server.send_pyobj(dict(head_rgb=np.full((1, 1, 3), 7, np.uint8)))

        thread = threading.Thread(target=late_then_fresh, daemon=True)
        thread.start()
        camera.timeout_s = 2.
        rgb, _ = camera.head_rgb(monotonic(), monotonic() + 5.)
        thread.join(2.)
        np.testing.assert_array_equal(rgb, [[[7, 7, 7]]])

    def test_calibration_identity_names_the_zmq_stream(self):
        self.assertEqual(camera_name(SimpleNamespace(camera_topic=None, camera_zmq="10.0.0.1:5555",
                                                     camera_stream="head_rgb")), "zmq://10.0.0.1:5555/head_rgb")
        self.assertEqual(camera_name(SimpleNamespace(camera_topic="/head/image", camera_zmq=None,
                                                     camera_stream="head_rgb")), "/head/image")


if __name__ == "__main__":
    unittest.main()
