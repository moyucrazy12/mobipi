import json
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

from rby1_mobipi.real.scene_registration import (
    HeadCamera, SceneRegistration, align_outlines, body_mask, fit_se2, odometry_to_base, pixel_points, ransac_se2,
    render_moved_view, se2_inverse, se2_matrix, table_mask, turn_drive_turn)
from rby1_mobipi.real.scene_servo import (
    FrameReplay, ZmqRgbd, demo_registration, intrinsics_from_json, load_demo_frame, save_frames)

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


class MaskTest(unittest.TestCase):
    """The failure of 2026-12-15: the arms, fixed in the head image, outvoted a plain table 10 cm off."""

    def setUp(self):
        self.rgb, self.depth, self.camera = textured_scene()
        self.plain = (128 + (self.rgb.astype(float) - 128) * .5).astype(np.uint8)  # a plain table: few features
        self.grippers = self.camera.to_base(np.array([[45., 190.], [179., 190.]]), np.array([.45, .45]))
        self.arms = [cv2.resize(textured_scene(seed=s)[0], (50, 40)) for s in (9, 11)]

    def paint_arms(self, rgb, depth):
        """Same pixels in demo and live, with network depth smeared far behind them (not near the grippers)."""
        for arm, cols in zip(self.arms, (slice(20, 70), slice(154, 204))):
            rgb[184:224, cols], depth[184:224, cols] = arm, 1.4

    def test_arms_in_view_no_longer_fake_the_goal(self):
        demo_rgb, demo_depth = self.plain.copy(), self.depth.copy()
        self.paint_arms(demo_rgb, demo_depth)
        moved = (0., -.1, 0.)
        live_rgb, live_depth = render_moved_view(self.plain, self.depth, self.camera, moved)
        self.paint_arms(live_rgb, live_depth)
        unmasked = SceneRegistration(demo_rgb, demo_depth, self.camera, exclude_points=self.grippers)
        self.assertLess(np.hypot(*unmasked.estimate(live_rgb, live_depth).goal[:2]), .01)  # "already there"
        arms = body_mask(self.depth.shape, self.camera, self.grippers)
        self.assertTrue(arms[190, 45] and arms[223, 45] and arms[190, 179] and not arms[100, 112])
        masked = SceneRegistration(demo_rgb, demo_depth, self.camera, exclude_points=self.grippers, mask=~arms)
        estimate = masked.estimate(live_rgb, live_depth)
        np.testing.assert_allclose(estimate.goal[:2], se2_inverse(moved)[:2], atol=.005)

    def test_table_mask_keeps_the_table_and_follows_it_when_the_room_changes(self):
        mask, height = table_mask(self.depth, self.camera)
        self.assertAlmostEqual(height, .85, delta=.01)
        points, valid = pixel_points(self.depth, self.camera)
        heights = points[:, 2].reshape(self.depth.shape)
        self.assertTrue(mask[heights < .86].mean() > .95)  # the counter
        self.assertFalse(mask[heights > 1.2].any())  # the wall well above it
        moved = (-.06, .08, np.deg2rad(3))
        live_rgb, live_depth = render_moved_view(self.rgb, self.depth, self.camera, moved)
        live_points, _ = pixel_points(live_depth, self.camera)
        room = (live_points[:, 2] > 1.2).reshape(self.depth.shape)
        live_rgb[room] = textured_scene(seed=21)[0][room]  # the room behind the table changed
        registration = SceneRegistration(self.rgb, self.depth, self.camera, mask=mask)
        estimate = registration.estimate(live_rgb, live_depth)
        np.testing.assert_allclose(estimate.goal[:2], se2_inverse(moved)[:2], atol=.005)

    def test_demo_registration_anchors(self):
        obs = {"head_ee_pos": (.136, 0., 1.359), "head_ee_quat": head_quaternion(), "base_pose": (0., 0., 0.),
               "left_ee_pos": self.grippers[0], "right_ee_pos": self.grippers[1]}
        _, table, height = demo_registration(self.rgb, self.depth, obs, INTRINSICS, anchor="table")
        _, scene, none = demo_registration(self.rgb, self.depth, obs, INTRINSICS, anchor="scene")
        self.assertAlmostEqual(height, .85, delta=.01)
        self.assertIsNone(none)
        self.assertFalse(table[190, 45] or scene[190, 45] or table[5, 112])  # arms never, room only in "scene"
        self.assertTrue(scene[5, 112] and table[100, 112])
        with self.assertRaises(ValueError):
            demo_registration(self.rgb, self.depth, obs, INTRINSICS, anchor="room")

    def test_no_table(self):
        wall_only = np.full((224, 224), .8, np.float32)  # every pixel 0.8 m along the optical axis: no surface
        camera = HeadCamera.from_head_pose(INTRINSICS, (.136, 0., 1.359), head_quaternion(pitch=0.))
        self.assertEqual(table_mask(wall_only, camera), (None, None))


def table_scene(table_seed=1):
    """A head view of a table (0.72 m high, 0.6 x 0.65 m) standing on a textured floor."""
    floor = cv2.resize(cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (56, 56, 3)).astype(np.uint8),
                                        (0, 0), 1.), (224, 224))
    top = cv2.resize(cv2.GaussianBlur(np.random.default_rng(table_seed).integers(150, 255, (28, 28, 3))
                                      .astype(np.uint8), (0, 0), 1.), (224, 224))
    camera = HeadCamera.from_head_pose(INTRINSICS, (.136, 0., 1.359), head_quaternion())
    v, u = np.mgrid[:224, :224].astype(float)
    rays = np.stack([(u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, np.ones_like(u)], -1)
    rays = rays @ camera.base_from_camera[:3, :3].T
    origin = camera.base_from_camera[:3, 3]
    to_table, to_floor = (.72 - origin[2]) / rays[..., 2], -origin[2] / rays[..., 2]
    x, y = origin[0] + to_table * rays[..., 0], origin[1] + to_table * rays[..., 1]
    on_table = (to_table > 0) & (x > .45) & (x < 1.05) & (y > -.35) & (y < .3)
    return np.where(on_table[..., None], top, floor), np.where(on_table, to_table, to_floor).astype(np.float32), camera


class TableOutlineTest(unittest.TestCase):
    """The table's edge places the robot when nothing on the table looks like the demo any more."""

    def test_finds_the_table_when_all_on_it_changed(self):
        rgb, depth, camera = table_scene()
        obs = {"head_ee_pos": (.136, 0., 1.359), "head_ee_quat": head_quaternion(), "base_pose": (0., 0., 0.),
               "left_ee_pos": (.27, .28, .93), "right_ee_pos": (.27, -.28, .93)}
        registration, _, height = demo_registration(rgb, depth, obs, INTRINSICS)
        self.assertAlmostEqual(height, .72, delta=.005)
        other = table_scene(table_seed=7)[0]
        for moved in [(0., .1, 0.), (-.05, -.25, np.deg2rad(6)), (.08, .3, np.deg2rad(-8)), (0., 0., np.deg2rad(10))]:
            with self.subTest(moved=moved):
                live_rgb, live_depth = render_moved_view(rgb, depth, camera, moved)
                points, _ = pixel_points(live_depth, camera)
                top = (np.abs(points[:, 2] - .72) < .01).reshape(depth.shape)
                live_rgb[top] = render_moved_view(other, depth, camera, moved)[0][top]
                for scale in (1., .88):  # network depth with another scale
                    estimate = registration.estimate(live_rgb, live_depth * scale)
                    np.testing.assert_allclose(estimate.goal[:2], se2_inverse(moved)[:2], atol=.015)
                    self.assertAlmostEqual(estimate.goal[2], se2_inverse(moved)[2], delta=np.deg2rad(.6))

    def test_align_outlines(self):
        rng = np.random.default_rng(3)
        square = np.concatenate([np.column_stack([np.linspace(0, .6, 60), np.full(60, y)]) for y in (0., .5)]
                                + [np.column_stack([np.full(50, x), np.linspace(0, .5, 50)]) for x in (0., .6)])
        square += [.5, -.25]
        goal = (.04, -.12, np.deg2rad(5))
        m = se2_matrix(*goal)
        live = square @ m[:2, :2].T + m[:2, 2] + rng.normal(0, .003, square.shape)
        pose, fit = align_outlines(square, live[:150])  # part of the live outline is hidden
        np.testing.assert_allclose(pose[:2], goal[:2], atol=.006)
        self.assertAlmostEqual(pose[2], goal[2], delta=np.deg2rad(.5))
        self.assertGreater(fit, .6)
        self.assertEqual(align_outlines(square[:10], live), (None, 0.))


class FrameReplayTest(unittest.TestCase):
    def test_saved_frames_replay_in_order(self):
        rgb, depth, _ = textured_scene()
        with tempfile.TemporaryDirectory() as folder:
            save_frames(Path(folder) / "a.npz", [(rgb, depth), (rgb[::-1].copy(), depth)])
            save_frames(Path(folder) / "b.npz", [(rgb, None)])
            save_frames(Path(folder) / "c.npz", [])
            replay = FrameReplay([Path(folder) / n for n in ("a.npz", "b.npz", "c.npz")])
            first, second, third = replay.read(), replay.read(), replay.read()
            self.assertIsNone(replay.read())
        np.testing.assert_array_equal(first[0], rgb)
        np.testing.assert_array_equal(second[0], rgb[::-1])
        np.testing.assert_allclose(first[1], depth)
        self.assertIsNone(third[1])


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
        # Never further forward (towards the table) than the start or the goal: 2026-12-15 a goal at x -0.1 cm,
        # y +12.8 cm started with a 27 cm drive forward, towards the table.
        for goal in [(-.001, .128, 0.), (-.07, .04, 0.), (.05, -.06, np.deg2rad(4)), (0., .03, 0.), (-.2, 0., 0.)]:
            with self.subTest(goal=goal):
                pose, along = np.eye(3), []
                for kind, value in turn_drive_turn(*goal, max_heading_rad=np.deg2rad(25)):
                    pose = pose @ (se2_matrix(value, 0, 0) if kind == "drive" else se2_matrix(0, 0, value))
                    along.append(pose[0, 2])
                self.assertLessEqual(max(along), max(0., goal[0]) + 1e-9)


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
