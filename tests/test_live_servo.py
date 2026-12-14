import unittest
from types import SimpleNamespace

import numpy as np

from rby1_mobipi.experiments.image_registration import Alignment
from rby1_mobipi.real.live_servo import (
    MAX_TRAVEL_CEILING_M, MAX_YAW_CEILING_RAD, PRIOR_JACOBIAN, LiveServo, broyden, nav2_goal_tolerance,
    relative_pose, travel_limits,
)
from rby1_mobipi.real.refinement import HARD_LIMITS, StopRefinement


class SimulatedBase:
    """Differential base whose cube pixel offset is linear in its pose."""

    def __init__(self, true_jacobian, start_flow, *, lose_cube_after=None, min_turn_rate=0.):
        self.t, self.pose = 0., np.zeros(3)
        self.velocity = np.zeros(2)
        self.jacobian, self.start_flow = true_jacobian, np.asarray(start_flow, float)
        self.commands, self.frames, self.lose_cube_after = [], 0, lose_cube_after
        self.min_turn_rate = min_turn_rate

    def clock(self):
        return self.t

    def pause(self, seconds):
        x, y, yaw = self.pose
        forward, turn = self.velocity
        turn = turn if abs(turn) >= self.min_turn_rate else 0.  # Wheel deadband.
        self.pose = np.array([x + forward * np.cos(yaw) * seconds, y + forward * np.sin(yaw) * seconds,
                              yaw + turn * seconds])
        self.t += seconds

    def publish(self, forward, turn):
        self.commands.append((forward, turn))
        self.velocity = np.array([forward, turn])

    def odometry(self):
        x, y, yaw = self.pose
        return dict(xy_m=[x, y], quaternion_xyzw=[0., 0., np.sin(yaw / 2), np.cos(yaw / 2)])

    def flow(self):
        return self.start_flow + self.jacobian @ self.pose[[0, 2]]

    def wait_stopped(self, after, deadline):
        if np.any(self.velocity):
            raise StopRefinement("base_stop_unverified")

    def verify_posture(self, joints, after, deadline):
        pass

    def check_stationary_posture(self, joints):
        self.wait_stopped(None, None)

    def head_rgb(self, after, deadline):
        self.frames += 1
        self.pause(.1)
        return np.zeros((224, 224, 3), np.uint8), self.t

    def align(self, image):
        if self.lose_cube_after is not None and self.frames > self.lose_cube_after:
            return Alignment("cube_missing", {})
        return Alignment("ok", {}, flow=self.flow())


def servo_for(base, **options):
    reference = SimpleNamespace(is_cube=True, joints={}, source_path="reference.npz", rgb=None,
                                matcher=lambda: base.align)
    return LiveServo(base, reference, base.publish, clock=base.clock, pause=base.pause, log=lambda _: None,
                     **options)


class LiveServoTest(unittest.TestCase):
    def test_converges_from_a_wrong_prior_at_low_speed(self):
        # Sensitivities 10-30 % off the prior; the target stays inside the travel limits.
        for mismatch in ([[1.3, 1.1], [1.1, 1.3]], [[.8, .9], [.9, .8]]):
            with self.subTest(mismatch=mismatch):
                self.check_convergence(SimulatedBase(PRIOR_JACOBIAN * mismatch, [-5.3, 3.9]))

    def check_convergence(self, base):
        result = servo_for(base, execute=True).run()
        self.assertEqual(result["stop_reason"], "image_converged")
        self.assertLessEqual(result["iterations"][-1]["error_px"], 1.5)
        commands = np.array(base.commands)
        self.assertLessEqual(np.abs(commands[:, 0]).max(), .01 + 1e-9)
        self.assertLessEqual(np.abs(commands[:, 1]).max(), np.deg2rad(1.) + 1e-9)
        self.assertEqual(tuple(commands[-1]), (0., 0.))
        for row in result["iterations"][:-1]:
            self.assertLessEqual(abs(row["step"]["forward_cm"]), 100 * HARD_LIMITS[0] + 1e-9)
            self.assertLessEqual(abs(row["step"]["yaw_deg"]), 2. + 1e-9)

    def test_converges_from_twenty_centimetres_with_larger_steps(self):
        base = SimulatedBase(PRIOR_JACOBIAN, PRIOR_JACOBIAN @ [-.2, np.deg2rad(-3.)])
        result = servo_for(base, execute=True, max_step_m=.03, max_travel_m=.25,
                           max_yaw_rad=np.deg2rad(15.)).run()
        self.assertEqual(result["stop_reason"], "image_converged")
        self.assertLessEqual(max(abs(row["step"]["forward_cm"]) for row in result["iterations"][:-1]), 3. + 1e-9)
        self.assertLess(len(result["iterations"]), 20)

    def test_tiny_turns_are_skipped_instead_of_timing_out(self):
        # The base ignores turn rates below 0.2 deg/s, as observed on the lab robot.
        base = SimulatedBase(PRIOR_JACOBIAN, PRIOR_JACOBIAN @ [-.15, np.deg2rad(-.4)],
                             min_turn_rate=np.deg2rad(.2))
        result = servo_for(base, execute=True, max_step_m=.02, max_travel_m=.2).run()
        self.assertEqual(result["stop_reason"], "image_converged")

    def test_envelope_rejects_fast_or_long_settings(self):
        base = SimulatedBase(PRIOR_JACOBIAN, [0., 0.])
        for options in (dict(speed_mps=.05), dict(max_step_m=.05), dict(max_travel_m=.6),
                        dict(max_yaw_rad=np.deg2rad(35.))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                servo_for(base, execute=True, **options)

    def test_travel_limits_follow_the_nav2_goal_tolerance(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            params = Path(folder) / "nav2_params.yaml"
            params.write_text("""controller_server:
  ros__parameters:
    general_goal_checker:
      plugin: nav2_controller::SimpleGoalChecker
      xy_goal_tolerance: 0.25
      yaw_goal_tolerance: 0.25
    FollowPath:
      xy_goal_tolerance: 0.25
""")
            self.assertEqual(nav2_goal_tolerance(params), (.25, .25))
            (params.parent / "empty.yaml").write_text("controller_server: {}\n")
            with self.assertRaises(ValueError):
                nav2_goal_tolerance(params.parent / "empty.yaml")
        np.testing.assert_allclose(travel_limits(.25, .25), (.375, .375))
        self.assertEqual(travel_limits(.5, .5), (MAX_TRAVEL_CEILING_M, MAX_YAW_CEILING_RAD))
        with self.assertRaises(ValueError):
            travel_limits(.25, .25, margin=.5)

    def test_dry_run_proposes_without_publishing(self):
        base = SimulatedBase(PRIOR_JACOBIAN, [-5.3, 3.9])
        result = servo_for(base, execute=False).run()
        self.assertEqual(result["stop_reason"], "dry_run_proposal")
        self.assertEqual(base.commands, [])
        step = result["iterations"][0]["step"]
        self.assertLess(step["forward_cm"], 0)  # Cube too low in the image: back up.
        self.assertGreater(step["yaw_deg"], 0)  # Cube left of the reference: turn left.

    def test_lost_cube_stops_with_zero_velocity(self):
        base = SimulatedBase(PRIOR_JACOBIAN, [-5.3, 3.9], lose_cube_after=2)
        result = servo_for(base, execute=True).run()
        self.assertEqual(result["stop_reason"], "low_visual_confidence")
        self.assertEqual(base.commands[-1], (0., 0.))
        self.assertFalse(np.any(base.velocity))

    def test_travel_limit_stops_a_runaway_view(self):
        # The image does not respond to motion, so the servo keeps stepping until the limit.
        base = SimulatedBase(np.zeros((2, 2)), [-5.3, 3.9])
        result = servo_for(base, execute=True, max_travel_m=.015, max_yaw_rad=np.deg2rad(3.)).run()
        self.assertEqual(result["stop_reason"], "travel_limit")
        self.assertFalse(np.any(base.velocity))
        forward, lateral, yaw = relative_pose((0., 0., 0.), base.pose)
        self.assertLess(np.hypot(forward, lateral), .02)
        self.assertLess(abs(yaw), np.deg2rad(3.5))

    def test_posture_failure_names_the_offending_joints(self):
        base = SimulatedBase(PRIOR_JACOBIAN, [-5.3, 3.9])
        base.joints = SimpleNamespace(name=["torso_1", "head_1"], position=[.8135, .8723], velocity=[0., 0.])

        def off_posture(*_):
            raise StopRefinement("reference_posture_unverified")

        base.verify_posture = off_posture
        servo = servo_for(base, execute=True)
        servo.reference.joints = {"torso_1": .7912, "head_1": .8727}
        result = servo.run()
        self.assertEqual(result["stop_reason"], "reference_posture_unverified")
        self.assertEqual(list(result["posture_deviation_rad"]), ["torso_1"])

    def test_slow_camera_replies_are_retried(self):
        base = SimulatedBase(PRIOR_JACOBIAN, [-1., .5])
        capture, failures = base.head_rgb, iter([True, True, False])

        def flaky(*args):
            if next(failures, False):
                raise StopRefinement("stale_image")
            return capture(*args)

        base.head_rgb = flaky
        result = servo_for(base, execute=True).run()
        self.assertEqual(result["stop_reason"], "image_converged")

    def test_cancel_stops_immediately(self):
        base = SimulatedBase(PRIOR_JACOBIAN, [-5.3, 3.9])
        result = servo_for(base, execute=True, cancelled=lambda: True).run()
        self.assertEqual(result["stop_reason"], "cancelled")
        self.assertFalse(np.any(base.velocity))

    def test_broyden_ignores_tiny_steps_and_rejects_degenerate_updates(self):
        np.testing.assert_array_equal(broyden(PRIOR_JACOBIAN, np.array([1e-4, 0.]), np.ones(2)), PRIOR_JACOBIAN)
        updated = broyden(PRIOR_JACOBIAN, np.array([.01, 0.]), np.array([0., 0.]), rate=1.)
        self.assertFalse(np.allclose(updated[:, 0], 0.))  # Collapsing a column would be ill-conditioned.


if __name__ == "__main__":
    unittest.main()
