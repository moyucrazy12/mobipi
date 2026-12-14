import json
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

from rby1_mobipi.real.scene_registration import (
    HeadCamera, SceneRegistration, fit_se2, odometry_to_base, ransac_se2, render_moved_view, se2_inverse,
    se2_matrix, turn_drive_turn)
from rby1_mobipi.real.scene_servo import ZmqRgbd, intrinsics_from_json, load_demo_frame

PITCH = .611  # head_1 of the demos: the head looks down 35 deg
INTRINSICS = (120., 160., 111.5, 111.5)


def head_quaternion(pitch=PITCH, yaw=0.):
    """w, x, y, z of a head frame turned by yaw, then pitched down."""
    cy, sy, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return np.array([cy * cp, -sy * sp, cy * sp, sy * cp])


def textured_scene(seed=0):
    """A head view of a counter (horizontal, 0.85 m high) in front of a wall, with random texture."""
    rng = np.random.default_rng(seed)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (56, 56, 3)).astype(np.uint8), (0, 0), 1.)
    rgb = cv2.resize(texture, (224, 224), interpolation=cv2.INTER_CUBIC)
    camera = HeadCamera.from_head_pose(INTRINSICS, (.136, 0., 1.359), head_quaternion())
    v, u = np.mgrid[:224, :224].astype(float)
    rays = np.stack([(u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, np.ones_like(u)], -1)
    rays_base = rays @ camera.base_from_camera[:3, :3].T
    origin = camera.base_from_camera[:3, 3]
    to_counter = (.85 - origin[2]) / rays_base[..., 2]  # along the ray, in units of camera z
    to_wall = (1.3 - origin[0]) / rays_base[..., 0]
    z = np.where((to_counter > 0) & (origin[0] + to_counter * rays_base[..., 0] < 1.3), to_counter, to_wall)
    return rgb, z.astype(np.float32), camera


class Se2FitTest(unittest.TestCase):
    def test_exact_and_with_outliers(self):
        rng = np.random.default_rng(1)
        source = rng.uniform(-1, 1, (60, 2))
        pose = (.07, -.03, np.deg2rad(6))
        m = se2_matrix(*pose)
        target = source @ m[:2, :2].T + m[:2, 2]
        np.testing.assert_allclose(fit_se2(source, target), pose, atol=1e-9)
        target[:20] += rng.uniform(-.3, .3, (20, 2))  # a third of the matches are wrong
        found, inliers = ransac_se2(source, target)
        np.testing.assert_allclose(found, pose, atol=1e-6)
        self.assertEqual(inliers.sum(), 40)

    def test_no_consensus(self):
        self.assertIsNone(ransac_se2(np.zeros((2, 2)), np.zeros((2, 2)))[0])

    def test_inverse_and_odometry_frame(self):
        pose = (.3, -.2, .4)
        np.testing.assert_allclose(se2_matrix(*se2_inverse(pose)) @ se2_matrix(*pose), np.eye(3), atol=1e-12)
        base = (4.6, -9.5, -2.7)
        world = (se2_matrix(*base) @ [.5, .1, 1.])[:2]
        np.testing.assert_allclose(odometry_to_base([[*world, 1.2]], base), [[.5, .1, 1.2]], atol=1e-12)

    def test_head_pose_recorded_in_the_odometry_frame(self):
        base = (4.6, -9.5, -2.7)
        head = (se2_matrix(*base) @ [.136, 0., 1.])[:2]
        moved = HeadCamera.from_head_pose(INTRINSICS, (*head, 1.359), head_quaternion(yaw=base[2]), base)
        still = HeadCamera.from_head_pose(INTRINSICS, (.136, 0., 1.359), head_quaternion())
        np.testing.assert_allclose(moved.base_from_camera, still.base_from_camera, atol=1e-9)
        uv = np.array([[30., 50.], [200., 190.]])
        points = still.to_base(uv, np.array([1., 2.]))
        np.testing.assert_allclose(still.to_pixels(points)[0], uv, atol=1e-9)


class SceneRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.rgb, self.depth, self.camera = textured_scene()
        self.registration = SceneRegistration(self.rgb, self.depth, self.camera)

    def test_goal_of_moved_views(self):
        for moved in [(0., 0., 0.), (.06, 0., 0.), (-.1, .04, 0.), (0., -.05, np.deg2rad(6)),
                      (.05, .03, np.deg2rad(-8))]:
            with self.subTest(moved=moved):
                estimate = self.registration.estimate(*render_moved_view(self.rgb, self.depth, self.camera, moved))
                self.assertIsNotNone(estimate.goal)
                np.testing.assert_allclose(estimate.goal[:2], se2_inverse(moved)[:2], atol=.004)
                self.assertAlmostEqual(estimate.goal[2], se2_inverse(moved)[2], delta=np.deg2rad(.3))

    def test_live_depth_scale_does_not_matter(self):
        moved = (-.1, .04, np.deg2rad(5))
        live_rgb, live_depth = render_moved_view(self.rgb, self.depth, self.camera, moved)
        for depth in (live_depth * .85, live_depth * 1.15, None):
            estimate = self.registration.estimate(live_rgb, depth)
            np.testing.assert_allclose(estimate.goal[:2], se2_inverse(moved)[:2], atol=.004)

    def test_converges_with_wrong_intrinsics_and_demo_depth(self):
        registration = SceneRegistration(self.rgb, self.depth * 1.15, HeadCamera.from_head_pose(
            (180., 180., 111.5, 111.5), (.136, 0., 1.359), head_quaternion()))
        pose = np.array([-.12, .05, np.deg2rad(8)])
        for _ in range(6):
            estimate = registration.estimate(*render_moved_view(self.rgb, self.depth, self.camera, pose))
            m = se2_matrix(*pose) @ se2_matrix(*estimate.goal)
            pose = np.array([m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0])])
        self.assertLess(np.hypot(*pose[:2]), .005)
        self.assertLess(abs(pose[2]), np.deg2rad(.3))

    def test_a_different_scene_gives_no_goal(self):
        other_rgb, other_depth, _ = textured_scene(seed=5)
        self.assertIsNone(self.registration.estimate(other_rgb, other_depth).goal)

    def test_grippers_moving_with_the_robot_are_left_out(self):
        rgb = self.rgb.copy()
        rgb[150:200, 20:70] = cv2.resize(textured_scene(seed=9)[0], (50, 50))  # "gripper" in the demo frame
        gripper = self.camera.to_base(np.array([[45., 175.]]), self.depth[175:176, 45])
        moved = (-.08, .03, np.deg2rad(4))
        live_rgb, live_depth = render_moved_view(rgb, self.depth, self.camera, moved)
        live_rgb[150:200, 20:70], live_depth[150:200, 20:70] = rgb[150:200, 20:70], self.depth[150:200, 20:70]
        registration = SceneRegistration(rgb, self.depth, self.camera, exclude_points=gripper,
                                         exclude_radius_m=.2)
        estimate = registration.estimate(live_rgb, live_depth)
        np.testing.assert_allclose(estimate.goal[:2], se2_inverse(moved)[:2], atol=.005)
        self.assertFalse(any(np.all((uv > [30, 160]) & (uv < [60, 190])) for uv in estimate.reference_uv))


class TurnDriveTurnTest(unittest.TestCase):
    @staticmethod
    def execute(segments):
        pose = np.eye(3)
        headings = []
        for kind, value in segments:
            pose = pose @ (se2_matrix(value, 0, 0) if kind == "drive" else se2_matrix(0, 0, value))
            headings.append(np.arctan2(pose[1, 0], pose[0, 0]))
        return pose[0, 2], pose[1, 2], np.arctan2(pose[1, 0], pose[0, 0]), headings

    def test_reaches_the_goal_with_a_limited_heading(self):
        limit = np.deg2rad(20)
        for goal in [(.1, 0., .05), (.1, .03, 0.), (0., .03, np.deg2rad(5)), (-.05, -.04, np.deg2rad(-10)),
                     (.3, .02, 0.), (-.07, .04, np.deg2rad(8)), (-.01, -.03, 0.)]:
            with self.subTest(goal=goal):
                segments = turn_drive_turn(*goal, max_heading_rad=limit)
                x, y, yaw, headings = self.execute(segments)
                np.testing.assert_allclose((x, y, yaw), goal, atol=1e-9)
                self.assertTrue(all(abs(h) <= limit + 1e-9 for h in headings))
        self.assertEqual(turn_drive_turn(.1, .002, 0.), [("drive", .1)])
        self.assertEqual(turn_drive_turn(0., 0., 0.), [])
        self.assertEqual(turn_drive_turn(0., .03, 0.)[0][0], "drive")  # backs up first
        self.assertLess(turn_drive_turn(0., .03, 0.)[0][1], 0)
        pose, along = np.eye(3), []  # a goal behind is reached backwards, never by passing it
        for kind, value in turn_drive_turn(-.07, .04, 0., max_heading_rad=np.deg2rad(25)):
            pose = pose @ (se2_matrix(value, 0, 0) if kind == "drive" else se2_matrix(0, 0, value))
            along.append(pose[0, 2])
        self.assertGreaterEqual(min(along), -.07 - 1e-9)


class DemoAndCameraTest(unittest.TestCase):
    def test_demo_frame_and_intrinsics(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "sequence_000"
            (folder / "head_rgb").mkdir(parents=True)
            (folder / "head_depth").mkdir()
            bgr = np.zeros((224, 224, 3), np.uint8)
            bgr[..., 0] = 255
            np.savez(folder / "head_rgb" / "frame_0.npz", frame=bgr)
            np.savez(folder / "head_depth" / "frame_0.npz", frame=np.full((224, 224, 1), 800., np.float32))
            samples = np.empty(1, dtype=object)
            samples[0] = {"obs": {"head_rgb": "head_rgb/frame_0.npz", "head_depth": "head_depth/frame_0.npz",
                                  "base_pose": np.zeros(3)}}
            np.savez(folder / "sequence_000.npz", arr_0=samples,
                     trajectory_metadata=np.array({"joint_names": "[]"}, dtype=object))
            rgb, depth, obs = load_demo_frame(folder)
            self.assertEqual(tuple(rgb[0, 0]), (0, 0, 255))
            self.assertAlmostEqual(float(depth[5, 5]), .8)
            calibration = Path(directory) / "head.json"
            calibration.write_text(json.dumps({"K": [[900, 0, 640], [0, 910, 360], [0, 0, 1]], "size": [720, 1280]}))
            np.testing.assert_allclose(intrinsics_from_json(calibration), (157.5, 283.11, 112., 112.), atol=.01)

    def test_zmq_rgbd(self):
        import zmq

        context = zmq.Context()
        server = context.socket(zmq.REP)
        port = server.bind_to_random_port("tcp://127.0.0.1")

        def serve():
            server.recv_pyobj()
            server.send_pyobj({"head_rgb": np.zeros((4, 4, 3), np.uint8),
                               "head_depth": np.full((4, 4, 1), 500., np.float32)})

        thread = threading.Thread(target=serve)
        thread.start()
        camera = ZmqRgbd(f"127.0.0.1:{port}")
        try:
            rgb, depth = camera.read()
        finally:
            thread.join()
            camera.close()
            server.close(linger=0)
            context.term()
        self.assertEqual((rgb.shape, depth.shape, float(depth[0, 0])), ((4, 4, 3), (4, 4), .5))


if __name__ == "__main__":
    unittest.main()
