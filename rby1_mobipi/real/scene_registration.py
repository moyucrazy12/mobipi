"""Where the base has to go to see what the demo saw: SE(2) from the head RGB-D, without calibration runs.

Features of the demo's first head frame are matched with the live frame (SIFT) and lifted to 3D with the
demo's depth, in the base frame. The goal is the planar base motion (x, y, yaw) under which these points
reproject onto their live pixels: the demo's base pose in the current base frame. A RANSAC fit between the demo
points and the live points (lifted with the live depth) only starts it and picks the matches that moved
together, normally the static scene; the robot's own grippers are left out because they move with it.

The live depth is not trusted beyond that start: network depth can be scaled differently in every frame, and
3D-3D alignment would stop short by that error. With reprojection, the demo pose is a fixed point whatever the
depth scale or the intrinsics: errors in those only make the steps towards it longer or shorter.

The head posture is the demo's (checked before), so one camera pose serves both frames: the head pose
recorded with the demo, with the optical frame of the camera on the head frame (x forward, z up).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

# Columns: the optical axes (x right, y down, z forward) in the head frame (x forward, y left, z up).
HEAD_FROM_OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def quaternion_matrix(wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(wxyz, dtype=float) / np.linalg.norm(wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass(frozen=True)
class HeadCamera:
    """Pinhole intrinsics of the head image as it arrives (224x224) and the camera's pose on the base."""

    fx: float
    fy: float
    cx: float
    cy: float
    base_from_camera: np.ndarray  # 4x4, optical frame

    @classmethod
    def from_head_pose(cls, intrinsics, head_position, head_quaternion_wxyz, base_pose=(0., 0., 0.)):
        """Head pose as the WBC recorder stores it: in the odometry frame, like base_pose (x, y, yaw)."""
        head = np.eye(4)
        head[:3, :3] = quaternion_matrix(head_quaternion_wxyz) @ HEAD_FROM_OPTICAL
        head[:3, 3] = head_position
        base = np.eye(4)
        base[:2, :2], base[:2, 3] = se2_matrix(*base_pose)[:2, :2], base_pose[:2]
        return cls(*map(float, intrinsics), base_from_camera=np.linalg.inv(base) @ head)

    @classmethod
    def from_recording(cls, intrinsics, obs):
        """From one observation of a WBC recording."""
        return cls.from_head_pose(intrinsics, obs["head_ee_pos"], obs["head_ee_quat"], obs["base_pose"])

    def with_intrinsics(self, intrinsics) -> "HeadCamera":
        """The same pose with other intrinsics, e.g. the live stream at another resolution than the demo."""
        fx, fy, cx, cy = map(float, intrinsics)
        return replace(self, fx=fx, fy=fy, cx=cx, cy=cy)

    def to_base(self, uv: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Pixels with their depth [m] to points in the base frame."""
        camera = np.column_stack([(uv[:, 0] - self.cx) / self.fx * z, (uv[:, 1] - self.cy) / self.fy * z, z])
        return camera @ self.base_from_camera[:3, :3].T + self.base_from_camera[:3, 3]

    def to_pixels(self, base_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points in the base frame to pixels and their depth [m]."""
        inverse = np.linalg.inv(self.base_from_camera)
        camera = base_points @ inverse[:3, :3].T + inverse[:3, 3]
        z = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.column_stack([self.fx * camera[:, 0] / z + self.cx, self.fy * camera[:, 1] / z + self.cy])
        return uv, z


def se2_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0., 0., 1.]])


def odometry_to_base(points, base_pose) -> np.ndarray:
    """Points recorded in the odometry frame (e.g. the grippers of a WBC recording) into the base frame."""
    points = np.array(points, dtype=float).reshape(-1, 3)
    inverse = np.linalg.inv(se2_matrix(*base_pose))
    points[:, :2] = points[:, :2] @ inverse[:2, :2].T + inverse[:2, 2]
    return points


def se2_inverse(pose) -> tuple[float, float, float]:
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return -c * x - s * y, s * x - c * y, -yaw


def fit_se2(source: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """Least-squares planar rigid motion with target = R(yaw) source + t (2D Kabsch)."""
    mean_s, mean_t = source.mean(0), target.mean(0)
    a, b = source - mean_s, target - mean_t
    yaw = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
    c, s = np.cos(yaw), np.sin(yaw)
    tx, ty = mean_t - np.array([c * mean_s[0] - s * mean_s[1], s * mean_s[0] + c * mean_s[1]])
    return float(tx), float(ty), float(yaw)


def ransac_se2(source, target, threshold_m=.02, iterations=400, min_span_m=.05, rng=None):
    """Planar rigid motion that most point pairs agree on, refined on those pairs. None without a consensus."""
    rng = np.random.default_rng(0) if rng is None else rng
    if len(source) < 3:
        return None, np.zeros(len(source), bool)
    best = np.zeros(len(source), bool)
    for _ in range(iterations):
        i, j = rng.choice(len(source), 2, replace=False)
        if np.linalg.norm(source[i] - source[j]) < min_span_m:
            continue
        pose = fit_se2(source[[i, j]], target[[i, j]])
        inliers = residuals(pose, source, target) < threshold_m
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 3:
        return None, best
    for _ in range(2):  # refit on the consensus, then take the consensus of the refit
        pose = fit_se2(source[best], target[best])
        best = residuals(pose, source, target) < threshold_m
    return pose, best


def residuals(pose, source, target):
    m = se2_matrix(*pose)
    return np.linalg.norm(source @ m[:2, :2].T + m[:2, 2] - target, axis=1)


@dataclass
class Estimate:
    goal: tuple[float, float, float] | None  # the demo's base pose in the current base frame: x, y [m], yaw [rad]
    matches: int
    inliers: int
    rms_px: float = float("nan")  # reprojection error of the inliers
    reference_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), repr=False)
    live_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), repr=False)
    inlier_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, bool), repr=False)


class SceneRegistration:
    """The demo's first head frame, ready to be compared with live frames of the same head posture."""

    def __init__(self, rgb, depth_m, camera: HeadCamera, *, live_camera: HeadCamera | None = None, mask=None,
                 exclude_points=(), exclude_radius_m=.15,
                 max_depth_m=3., ratio=.9, upscale=2, start_threshold_m=.05, threshold_px=5., min_inliers=8):
        self.camera, self.max_depth_m, self.ratio, self.upscale = camera, max_depth_m, ratio, upscale
        self.live_camera = live_camera or camera
        self.start_threshold_m, self.threshold_px, self.min_inliers = start_threshold_m, threshold_px, min_inliers
        self.exclude = np.asarray(exclude_points, dtype=float).reshape(-1, 3)
        self.exclude_radius_m = exclude_radius_m
        self.sift = cv2.SIFT_create(contrastThreshold=.02)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.depth = np.asarray(depth_m, dtype=np.float32).reshape(np.shape(rgb)[:2])
        self.keypoints, self.descriptors = self._features(rgb, mask)

    def _features(self, rgb, mask=None):
        gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
        size = (gray.shape[1] * self.upscale, gray.shape[0] * self.upscale)
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC)  # 224 px is small for SIFT
        if mask is not None:
            mask = cv2.resize(np.asarray(mask, np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST)
        keypoints, descriptors = self.sift.detectAndCompute(gray, mask)
        uv = np.array([k.pt for k in keypoints], dtype=float).reshape(-1, 2) / self.upscale
        return uv, descriptors

    def _match(self, descriptors):
        if self.descriptors is None or descriptors is None or len(self.descriptors) < 2 or len(descriptors) < 2:
            return np.zeros((0, 2), int)
        forward = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        backward = {m.queryIdx: m.trainIdx for m in self.matcher.match(descriptors, self.descriptors)}
        return np.array([(m.queryIdx, m.trainIdx) for m, n in (p for p in forward if len(p) == 2)
                         if m.distance < self.ratio * n.distance and backward.get(m.trainIdx) == m.queryIdx],
                        dtype=int).reshape(-1, 2)

    def _points(self, uv, depth, camera=None):
        camera = camera or self.camera
        rows = np.clip(np.round(uv[:, 1]).astype(int), 0, depth.shape[0] - 1)
        cols = np.clip(np.round(uv[:, 0]).astype(int), 0, depth.shape[1] - 1)
        z = depth[rows, cols].astype(float)
        valid = np.isfinite(z) & (z > .1) & (z < self.max_depth_m)
        points = camera.to_base(uv, np.where(valid, z, 1.))
        if len(self.exclude):  # the robot's own grippers, which move with the head
            near = np.linalg.norm(points[:, None] - self.exclude[None], axis=2).min(1) < self.exclude_radius_m
            valid &= ~near
        return points, valid

    def reprojection(self, pose, ref_points, live_uv):
        """Pixel offsets of the demo points seen from the current base, under goal pose, to their live pixels."""
        m = se2_matrix(*pose)
        moved = ref_points.copy()
        moved[:, :2] = ref_points[:, :2] @ m[:2, :2].T + m[:2, 2]
        uv, z = self.live_camera.to_pixels(moved)
        offsets = uv - live_uv
        offsets[~(z > .05)] = 1e3  # behind the camera
        return offsets

    def refine(self, pose, ref_points, live_uv, iterations=20, huber_px=2.):
        """Gauss-Newton on the reprojection error, with Huber weights."""
        pose = np.asarray(pose, dtype=float)
        steps = np.array([1e-4, 1e-4, 1e-4])
        for _ in range(iterations):
            r = self.reprojection(pose, ref_points, live_uv).reshape(-1)
            jacobian = np.column_stack([
                (self.reprojection(pose + np.eye(3)[k] * steps[k], ref_points, live_uv).reshape(-1) - r) / steps[k]
                for k in range(3)])
            norms = np.repeat(np.linalg.norm(r.reshape(-1, 2), axis=1), 2)
            w = np.where(norms <= huber_px, 1., huber_px / np.maximum(norms, 1e-9))
            delta = np.linalg.lstsq(jacobian * w[:, None] ** .5, -r * w ** .5, rcond=None)[0]
            pose = pose + delta
            if np.abs(delta).max() < 1e-6:
                break
        return pose

    def estimate(self, rgb, depth_m=None) -> Estimate:
        """The goal from a live frame; its depth only helps to start, it may be None."""
        uv, descriptors = self._features(rgb)
        pairs = self._match(descriptors)
        if len(pairs) == 0:
            return Estimate(None, 0, 0)
        ref_uv, live_uv = self.keypoints[pairs[:, 0]], uv[pairs[:, 1]]
        ref_points, valid = self._points(ref_uv, self.depth)
        ref_uv, live_uv, ref_points = ref_uv[valid], live_uv[valid], ref_points[valid]
        if len(ref_points) < self.min_inliers:
            return Estimate(None, len(ref_points), 0, reference_uv=ref_uv, live_uv=live_uv,
                            inlier_mask=np.zeros(len(ref_points), bool))
        start = (0., 0., 0.)
        if depth_m is not None:
            live_depth = np.asarray(depth_m, dtype=np.float32).reshape(self.depth.shape)
            live_points, live_valid = self._points(live_uv, live_depth, self.live_camera)
            found, _ = ransac_se2(ref_points[live_valid, :2], live_points[live_valid, :2], self.start_threshold_m)
            start = found if found is not None else start
        inliers = np.ones(len(ref_points), bool)
        pose = np.asarray(start, dtype=float)
        for _ in range(3):  # refine on the inliers, then take the inliers of the refined pose
            pose = self.refine(pose, ref_points[inliers], live_uv[inliers])
            errors = np.linalg.norm(self.reprojection(pose, ref_points, live_uv), axis=1)
            inliers = errors < self.threshold_px
            if inliers.sum() < self.min_inliers:
                return Estimate(None, len(ref_points), int(inliers.sum()), reference_uv=ref_uv, live_uv=live_uv,
                                inlier_mask=inliers)
        rms = float(np.sqrt(np.mean(errors[inliers] ** 2)))
        return Estimate(tuple(map(float, pose)), len(ref_points), int(inliers.sum()), rms, ref_uv, live_uv, inliers)


def turn_drive_turn(x, y, yaw, *, max_heading_rad=np.deg2rad(20), lateral_tolerance_m=.005):
    """Segments that bring a base that cannot move sideways to (x, y, yaw) of its current frame.

    [("drive", m) | ("turn", rad), ...]. A sideways offset is driven at a heading of at most max_heading_rad: if
    the goal is too close for that, the base first moves away from it. A goal ahead is approached driving
    forward, one behind driving backward, so the base never passes the goal to come back.
    """
    if abs(y) <= lateral_tolerance_m:
        return [s for s in (("drive", x), ("turn", yaw)) if s[1] != 0]
    direction = 1. if x >= 0 else -1.  # backward: the forward solution of the mirrored goal, drives negated
    ahead_x, side = direction * x, direction * y
    backoff = max(0., abs(side) / np.tan(max_heading_rad) - ahead_x)
    ahead = ahead_x + backoff
    heading = float(np.arctan2(side, ahead))
    segments = [("drive", -direction * backoff), ("turn", heading), ("drive", direction * float(np.hypot(ahead, side))),
                ("turn", float(np.arctan2(np.sin(yaw - heading), np.cos(yaw - heading))))]
    return [s for s in segments if s[1] != 0]


def render_moved_view(rgb, depth_m, camera: HeadCamera, displacement):
    """The head image after the base moved by displacement (x, y, yaw) of its frame, from the RGB-D alone.

    For checks without the robot: the scene is the reference's point cloud, so hidden parts stay empty.
    """
    height, width = depth_m.shape
    v, u = np.mgrid[:height, :width]
    z = depth_m.reshape(-1).astype(float)
    valid = np.isfinite(z) & (z > 0)
    uv = np.column_stack([u.reshape(-1), v.reshape(-1)]).astype(float)[valid]
    points = camera.to_base(uv, z[valid])
    m = np.linalg.inv(se2_matrix(*displacement))
    moved = points.copy()
    moved[:, :2] = points[:, :2] @ m[:2, :2].T + m[:2, 2]
    new_uv, new_z = camera.to_pixels(moved)
    colors = np.asarray(rgb).reshape(-1, 3)[valid]
    cols = np.round(new_uv[:, 0]).astype(int)  # holes are filled below
    rows = np.round(new_uv[:, 1]).astype(int)
    zs = new_z
    inside = (zs > .05) & (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    order = np.flatnonzero(inside)[np.argsort(-zs[inside])]  # far first: near points overwrite them
    out_rgb = np.zeros_like(rgb)
    out_depth = np.full(depth_m.shape, np.nan, np.float32)
    hole = np.full(depth_m.shape, 255, np.uint8)
    out_rgb[rows[order], cols[order]] = colors[order]
    out_depth[rows[order], cols[order]] = zs[order]
    hole[rows[order], cols[order]] = 0
    return cv2.inpaint(np.ascontiguousarray(out_rgb), hole, 3, cv2.INPAINT_TELEA), out_depth
