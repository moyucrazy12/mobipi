import unittest

import numpy as np

from rby1_mobipi.real.scene_drive import POSTURE_JOINTS, SceneDrive, combine, relative
from rby1_mobipi.real.scene_registration import SceneRegistration, render_moved_view, se2_matrix
from tests.test_scene_registration import textured_scene

DEMO_JOINTS = {name: .1 * i for i, name in enumerate(POSTURE_JOINTS)}


class Clock:
    def __init__(self):
        self.t = 0.

    def __call__(self):
        return self.t


class SimBase:
    """A base on the odometry frame of the demo: pose (0, 0, 0) is the demo's. Coasts a little, ignores tiny turns."""

    def __init__(self, pose, clock, coast=.002, min_turn_rps=np.deg2rad(.2), turn_scale=1.):
        self.state, self.clock, self.coast, self.min_turn = np.array(pose, float), clock, coast, min_turn_rps
        self.odometry = self.state.copy()  # what the wheels report: turns are turn_scale times what they say
        self.turn_scale = turn_scale
        self.command, self.sent, self.joint_values = (0., 0.), [], dict(DEMO_JOINTS)

    ODOMETRY_POINT = (.2, -.15)  # the SDK's odometry follows a point off the turning centre

    def pose(self):
        m = se2_matrix(*self.odometry) @ se2_matrix(*self.ODOMETRY_POINT, 0.)
        return float(m[0, 2]), float(m[1, 2]), float(self.odometry[2])

    def joints(self):
        return dict(self.joint_values)

    def send(self, forward, turn):
        self.command = (forward, turn)
        self.sent.append(self.command)

    def stop(self):
        forward, turn = self.command
        self._move(np.sign(forward) * self.coast, np.sign(turn) * self.coast * 2)
        self.command = (0., 0.)
        self.sent.append(self.command)

    def _move(self, forward, turn):
        for name, scale in (("state", self.turn_scale), ("odometry", 1.)):
            m = se2_matrix(*getattr(self, name)) @ se2_matrix(forward, 0., turn * scale)
            setattr(self, name, np.array([m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0])]))

    def advance(self, dt):
        forward, turn = self.command
        self._move(forward * dt, turn * dt if abs(turn) >= self.min_turn else 0.)
        self.clock.t += dt


class SimCamera:
    def __init__(self, scene, base, lost=False):
        self.scene, self.base, self.lost = scene, base, lost
        self.other = textured_scene(seed=7)

    def read(self):
        if self.lost:
            return self.other[:2]
        rgb, depth, camera = self.scene
        return render_moved_view(rgb, depth, camera, tuple(self.base.state))


class SceneDriveTest(unittest.TestCase):
    def setUp(self):
        self.scene = textured_scene()
        self.registration = SceneRegistration(*self.scene)

    def drive(self, start, *, execute=True, lost=False, turn_scale=1., **options):
        clock = Clock()
        base = SimBase(start, clock, turn_scale=turn_scale)
        camera = SimCamera(self.scene, base, lost)
        drive = SceneDrive(base, camera, self.registration, DEMO_JOINTS, execute=execute, frames=3,
                           clock=clock, pause=base.advance, log=lambda *_: None, **options)
        return drive, base

    def test_drives_to_the_demo_pose(self):
        for start in ([-.1, .04, np.deg2rad(6)], [.06, -.05, np.deg2rad(-8)], [0., .03, 0.], [.1, .02, np.deg2rad(-5)]):
            with self.subTest(start=start):
                drive, base = self.drive(start, max_travel_m=.25)
                result = drive.run()
                self.assertEqual(result["stop_reason"], "converged")
                x, y, yaw = base.state
                self.assertLess(np.hypot(x, y), .015)
                self.assertLess(abs(yaw), np.deg2rad(1.))
                self.assertLessEqual(len(result["looks"]), 4)
                speeds = np.abs(np.array(base.sent))
                self.assertLessEqual(speeds[:, 0].max(), .01 + 1e-9)
                self.assertLessEqual(speeds[:, 1].max(), np.deg2rad(2) + 1e-9)
                np.testing.assert_allclose(result["final_pose"], relative(start, base.state), atol=.003)
                self.assertEqual(base.sent[-1], (0., 0.))

    def test_learns_when_the_base_turns_more_than_its_odometry_says(self):
        """2026-12-15: the camera saw 1.6x the sideways motion odometry reported; steps overshot back and forth."""
        for turn_scale in (1., 1.5, 1.7):
            with self.subTest(turn_scale=turn_scale):
                drive, base = self.drive([-.1, -.065, np.deg2rad(5.4)], max_travel_m=.3,
                                         max_yaw_rad=np.deg2rad(10), turn_scale=turn_scale)
                result = drive.run()
                self.assertEqual(result["stop_reason"], "converged")
                self.assertLess(np.hypot(*base.state[:2]), .015)
                self.assertLessEqual(len(result["looks"]), 3)
                goals = np.array([look["goal"] for look in result["looks"]])
                # On the robot the sideways offset went +6.7, -4.9, +2.8, -1.4 cm: now at most a little past it.
                self.assertTrue(np.all(goals[1:, 1] * np.sign(goals[0, 1]) > -.012))
                self.assertTrue(np.all(goals[1:, 2] * np.sign(goals[0, 2]) > -np.deg2rad(2.)))

    def test_gains_never_make_steps_larger(self):
        """2026-12-15: after a move, a look disagreed with odometry; a gain of 0.5 doubled the next step."""
        drive, _ = self.drive([0., 0., 0.])
        moved = se2_matrix(.117, .023, .092)  # what odometry measured, the goals of the looks around it:
        drive.update_gains((.118, .024, .098), (-.001, .064, -.125), moved)
        self.assertTrue(np.all(drive.gains >= 1.) and np.all(drive.gains <= 2.))
        self.assertEqual(drive.gains[1], 1.)  # sideways: camera and odometry disagree on the direction
        drive.update_gains((0., .1, 0.), (0., .08, 0.), se2_matrix(0., .05, 0.))  # camera saw less than odometry
        self.assertEqual(drive.gains[1], 1.)

    def test_dry_run_only_looks(self):
        drive, base = self.drive([-.08, .02, np.deg2rad(4)], execute=False)
        result = drive.run()
        self.assertEqual(result["stop_reason"], "dry_run")
        self.assertFalse(any(command != (0., 0.) for command in base.sent))
        self.assertEqual(len(result["looks"]), 1)

    def test_travel_limit_is_checked_before_moving(self):
        drive, base = self.drive([-.12, .05, 0.], max_travel_m=.08)
        self.assertEqual(drive.run()["stop_reason"], "travel_limit")
        self.assertFalse(any(command != (0., 0.) for command in base.sent))

    def test_wrong_posture_stops_before_moving(self):
        drive, base = self.drive([-.05, 0., 0.])
        base.joint_values["head_1"] += .1
        reason = drive.run()["stop_reason"]
        self.assertTrue(reason.startswith("posture_mismatch") and "head_1" in reason)
        self.assertFalse(any(command != (0., 0.) for command in base.sent))

    def test_lost_scene_stops(self):
        looks = []
        drive, base = self.drive([-.05, 0., 0.], lost=True, on_look=lambda *look: looks.append(look))
        self.assertTrue(drive.run()["stop_reason"].startswith("no_estimate"))
        self.assertFalse(any(command != (0., 0.) for command in base.sent))
        (index, _, frames), = looks  # the frames of the failed look are kept for replay
        self.assertEqual(index, 0)
        self.assertEqual(len(frames), 6)

    def test_every_look_hands_over_its_frames(self):
        looks = []
        drive, _ = self.drive([-.08, .03, 0.], on_look=lambda *look: looks.append(look))
        result = drive.run()
        self.assertEqual([i for i, _, _ in looks], list(range(len(result["looks"]))))
        self.assertTrue(all(last is not None and len(frames) >= 3 for _, last, frames in looks))

    def test_cancel_stops_the_base(self):
        drive, base = self.drive([-.1, 0., 0.])
        sends = []
        original = base.send
        base.send = lambda *command: (sends.append(command), original(*command))
        drive.cancelled = lambda: len(sends) > 5
        self.assertEqual(drive.run()["stop_reason"], "cancelled")
        self.assertEqual(base.sent[-1], (0., 0.))

    def test_envelope(self):
        for options in ({"speed_mps": .05}, {"turn_rate_rps": np.deg2rad(10)}, {"max_travel_m": .6}):
            with self.subTest(**{k: str(v) for k, v in options.items()}), self.assertRaises(ValueError):
                self.drive([0., 0., 0.], **options)

    def test_helpers(self):
        goal, spread = combine([(.01, .02, .03), (.02, .02, .01), (.5, .02, .02)])
        np.testing.assert_allclose(goal, (.02, .02, .02))
        np.testing.assert_allclose(spread, (.01, 0., .01))
        np.testing.assert_allclose(relative((1., 2., np.pi / 2), (1., 3., np.pi / 2)), (1., 0., 0.), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
