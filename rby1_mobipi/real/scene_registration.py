"""Where the base has to go to see what the demo saw: SE(2) from the head RGB-D, without calibration runs.

Features of the demo's first head frame are matched with the live frame (SIFT) and lifted to 3D with the
demo's depth, in the base frame. The goal is the planar base motion (x, y, yaw) under which these points
reproject onto their live pixels: the demo's base pose in the current base frame. A RANSAC fit between the demo
points and the live points (lifted with the live depth) only starts it and picks the matches that moved
together, normally the static scene; the robot's own grippers are left out because they move with it.
Callers normally restrict the demo features to the table the task is on (table_mask) and leave out the image
region of the arms (body_mask): the room around the table changes between days, and the arms stay in the same
pixels whatever the base does, so they always vote for "already there". With the table's outline (table_outline,
from the depth, independent of texture), the outline of the live table starts the fit instead, and is the goal
on its own when too few features agree (what stands on the table changed since the demo).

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
    method: str = "features"  # "features" (refined on matches) or "outline" (the table's edge alone)
    outline_fit: float = float("nan")  # share of the demo's table outline that lies on the live one


class SceneRegistration:
    """The demo's first head frame, ready to be compared with live frames of the same head posture."""

    def __init__(self, rgb, depth_m, camera: HeadCamera, *, live_camera: HeadCamera | None = None, mask=None,
                 exclude_points=(), exclude_radius_m=.15, outline=None, outline_height=None, ignore=None,
                 min_outline_fit=.5, max_depth_m=3., ratio=.9, upscale=2, start_threshold_m=.05, threshold_px=5.,
                 min_inliers=8):
        """outline, outline_height: the demo's table outline (table_outline) and the table's height: then each
        live frame's table outline gives the start (and the goal when too few features agree); ignore: pixels
        of live frames that are not scene (the arms)."""
        self.outline = None if outline is None else np.asarray(outline, float).reshape(-1, 2)
        self.outline_height, self.ignore, self.min_outline_fit = outline_height, ignore, min_outline_fit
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

    def outline_goal(self, depth_m):
        """The goal from the live table's outline alone: (pose or None, fit)."""
        surface, _ = table_surface(depth_m, self.live_camera)
        if surface is None:
            return None, 0.
        live = table_outline(surface, self.live_camera, self.outline_height, self.ignore)
        pose, fit = align_outlines(self.outline, live)
        return (pose, fit) if pose is not None and fit >= self.min_outline_fit else (None, fit)

    def estimate(self, rgb, depth_m=None) -> Estimate:
        """The goal from a live frame; its depth only helps to start (with an outline: to find the table)."""
        live_depth = None if depth_m is None else np.asarray(depth_m, dtype=np.float32).reshape(self.depth.shape)
        outlined, fit = (None, float("nan"))
        if self.outline is not None and live_depth is not None:
            outlined, fit = self.outline_goal(live_depth)

        def fallback(matches=0, inliers=0, **found):  # the outline's goal when the features do not settle it
            if outlined is not None:
                return Estimate(outlined, matches, inliers, method="outline", outline_fit=fit, **found)
            return Estimate(None, matches, inliers, outline_fit=fit, **found)

        uv, descriptors = self._features(rgb)
        pairs = self._match(descriptors)
        if len(pairs) == 0:
            return fallback()
        ref_uv, live_uv = self.keypoints[pairs[:, 0]], uv[pairs[:, 1]]
        ref_points, valid = self._points(ref_uv, self.depth)
        ref_uv, live_uv, ref_points = ref_uv[valid], live_uv[valid], ref_points[valid]
        if len(ref_points) < self.min_inliers:
            return fallback(len(ref_points), 0, reference_uv=ref_uv, live_uv=live_uv,
                            inlier_mask=np.zeros(len(ref_points), bool))
        start = outlined or (0., 0., 0.)
        if outlined is None and live_depth is not None:
            live_points, live_valid = self._points(live_uv, live_depth, self.live_camera)
            found, _ = ransac_se2(ref_points[live_valid, :2], live_points[live_valid, :2], self.start_threshold_m)
            start = found if found is not None else start
        inliers = (np.linalg.norm(self.reprojection(start, ref_points, live_uv), axis=1) < 2 * self.threshold_px
                   if outlined is not None else np.ones(len(ref_points), bool))  # matches that agree with the table
        pose = np.asarray(start, dtype=float)
        for _ in range(3):  # refine on the inliers, then take the inliers of the refined pose
            if inliers.sum() < self.min_inliers:
                return fallback(len(ref_points), int(inliers.sum()), reference_uv=ref_uv, live_uv=live_uv,
                                inlier_mask=inliers)
            pose = self.refine(pose, ref_points[inliers], live_uv[inliers])
            errors = np.linalg.norm(self.reprojection(pose, ref_points, live_uv), axis=1)
            inliers = errors < self.threshold_px
        if inliers.sum() < self.min_inliers:
            return fallback(len(ref_points), int(inliers.sum()), reference_uv=ref_uv, live_uv=live_uv,
                            inlier_mask=inliers)
        rms = float(np.sqrt(np.mean(errors[inliers] ** 2)))
        return Estimate(tuple(map(float, pose)), len(ref_points), int(inliers.sum()), rms, ref_uv, live_uv, inliers,
                        outline_fit=fit)


def turn_drive_turn(x, y, yaw, *, max_heading_rad=np.deg2rad(20), lateral_tolerance_m=.005):
    """Segments that bring a base that cannot move sideways to (x, y, yaw) of its current frame.

    [("drive", m) | ("turn", rad), ...]. A sideways offset is driven at a heading of at most max_heading_rad: if
    the goal is too close for that, the base first backs up. The base never gets further forward than its
    start or the goal, whichever is further: in front is the table, and the demo's pose is known to be clear
    of it. (Until 2026-12-15 a goal just behind was approached by first driving forward past it.)
    """
    if abs(y) <= lateral_tolerance_m:
        return [s for s in (("drive", x), ("turn", yaw)) if s[1] != 0]
    if -x >= abs(y) / np.tan(max_heading_rad):  # far enough behind: back straight onto it, no forward motion
        heading = float(np.arctan2(-y, -x))
        return [s for s in (("turn", heading), ("drive", -float(np.hypot(x, y))),
                            ("turn", float(np.arctan2(np.sin(yaw - heading), np.cos(yaw - heading))))) if s[1] != 0]
    backoff = max(0., abs(y) / np.tan(max_heading_rad) - x)
    ahead = x + backoff
    heading = float(np.arctan2(y, ahead))
    segments = [("drive", -backoff), ("turn", heading), ("drive", float(np.hypot(ahead, y))),
                ("turn", float(np.arctan2(np.sin(yaw - heading), np.cos(yaw - heading))))]
    return [s for s in segments if s[1] != 0]


def pixel_points(depth_m, camera: HeadCamera, max_depth_m=3.):
    """Every pixel of a depth image in the base frame, (N, 3), and which ones have a usable depth."""
    height, width = depth_m.shape
    v, u = np.mgrid[:height, :width]
    z = np.asarray(depth_m, dtype=float).reshape(-1)
    valid = np.isfinite(z) & (z > .1) & (z < max_depth_m)
    uv = np.column_stack([u.reshape(-1), v.reshape(-1)]).astype(float)
    return camera.to_base(uv, np.where(valid, z, 1.)), valid


def table_surface(depth_m, camera: HeadCamera, *, heights_m=(.45, 1.3), reach_m=2.5, bin_m=.02, min_pixels=500,
                  min_extent_m=.15):
    """The top of the table in front of the robot: (pixel mask, height [m]), or (None, None) without one.

    The table is the most common height of the points ahead of the base (a horizontal surface collects most of
    them), and its largest connected patch in the image. A wrong depth scale moves the height but keeps the
    surface horizontal (it scales the scene about the camera), so this also works on live network depth.
    A patch needs min_pixels and min_extent_m in depth (a wall seen head-on puts pixels in every height bin).
    """
    shape = np.shape(depth_m)
    points, valid = pixel_points(depth_m, camera, reach_m)
    heights = points[:, 2]
    candidates = valid & (points[:, 0] > 0) & (heights > heights_m[0]) & (heights < heights_m[1])
    if candidates.sum() < min_pixels:
        return None, None
    counts, edges = np.histogram(heights[candidates], bins=np.arange(heights_m[0], heights_m[1] + bin_m, bin_m))
    peak = int(np.argmax(counts))
    near_peak = candidates & (np.abs(heights - (edges[peak] + bin_m / 2)) < bin_m)
    table_height = float(np.median(heights[near_peak]))
    surface = (candidates & (np.abs(heights - table_height) < bin_m)).reshape(shape).astype(np.uint8)
    surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(surface, connectivity=8)
    if count < 2:
        return None, None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    patch = labels == largest
    on_top = patch.reshape(-1) & valid & (np.abs(heights - table_height) < bin_m)
    if on_top.sum() < min_pixels:
        return None, None
    low, high = np.percentile(points[on_top, :2], [2, 98], axis=0)
    if high[0] - low[0] < min_extent_m:
        return None, None
    return patch, table_height


def table_mask(depth_m, camera: HeadCamera, *, band_m=(-.03, .3), margin_m=.05, **surface_options):
    """The pixels of the table in front of the robot and what stands on it: the part of the scene the task needs.

    The tabletop (table_surface) gives the table's extent on the floor plan; the mask keeps the points from just
    under it to band_m[1] above it, inside that extent plus margin_m. Floor, chairs, people and the robot's own
    arms (whose network depth is smeared towards the floor) fall outside.
    Returns (mask, table height [m]), or (None, None) without a table.
    """
    surface, table_height = table_surface(depth_m, camera, **surface_options)
    if surface is None:
        return None, None
    points, valid = pixel_points(depth_m, camera)
    heights = points[:, 2]
    top = surface.reshape(-1) & valid & (np.abs(heights - table_height) < .02)
    low, high = np.percentile(points[top, :2], [2, 98], axis=0)
    inside = np.all((points[:, :2] > low - margin_m) & (points[:, :2] < high + margin_m), axis=1)
    above = (heights > table_height + band_m[0]) & (heights < table_height + band_m[1])
    return (valid & inside & above).reshape(np.shape(depth_m)), table_height


def plane_points(uv, camera: HeadCamera, height):
    """Where the rays of pixels meet the horizontal plane at height [m]: (N, 2) in the base frame, and which do."""
    rays = np.column_stack([(uv[:, 0] - camera.cx) / camera.fx, (uv[:, 1] - camera.cy) / camera.fy,
                            np.ones(len(uv))]) @ camera.base_from_camera[:3, :3].T
    origin = camera.base_from_camera[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (height - origin[2]) / rays[:, 2]
    hits = np.isfinite(along) & (along > 0)
    return origin[:2] + np.where(hits, along, 0.)[:, None] * rays[:, :2], hits


def table_outline(surface, camera: HeadCamera, height, ignore=None, border_px=3, max_points=400):
    """The edge of the tabletop on its plane, (N, 2) in the base frame.

    The outline of the surface patch with its holes filled (what stands on the table does not count), without
    the parts where the patch only ends because the view does: the image border and the ignored pixels (the
    arms). The pixels are put on the plane by their rays, not their depth, so a depth scale error does not
    matter. At most max_points, evenly spread along the outline.
    """
    contours, _ = cv2.findContours(np.asarray(surface, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(np.shape(surface), np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    edge = (filled - cv2.erode(filled, np.ones((3, 3), np.uint8))).astype(bool)
    edge[:border_px], edge[-border_px:], edge[:, :border_px], edge[:, -border_px:] = False, False, False, False
    if ignore is not None:
        edge &= ~cv2.dilate(np.asarray(ignore, np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rows, cols = np.nonzero(edge)
    xy, hits = plane_points(np.column_stack([cols, rows]).astype(float), camera, height)
    xy = xy[hits]
    if len(xy) > max_points:
        xy = xy[np.linspace(0, len(xy) - 1, max_points).astype(int)]
    return xy


def align_outlines(reference, live, *, reach=(.4, .4, np.deg2rad(15)), cell_m=.01, cap_m=.05, inlier_m=.02):
    """The pose (x, y, yaw) that lays the reference outline onto the live one, and the share of it that fits.

    Searches a grid over reach (2 cm, 1 deg), then finer around the best, on a distance map of the live outline;
    distances are capped at cap_m, so parts of either outline the other lacks do not pull. The pose is in the
    convention of SceneRegistration: the demo's base pose in the current base frame. (None, 0.) on too few points.
    """
    reference, live = np.asarray(reference, float).reshape(-1, 2), np.asarray(live, float).reshape(-1, 2)
    if len(reference) < 20 or len(live) < 20:
        return None, 0.
    pad = np.hypot(*reach[:2]) + np.abs(reference).max() * reach[2] + cap_m
    low = np.minimum(live.min(0), reference.min(0)) - pad
    size = np.ceil((np.maximum(live.max(0), reference.max(0)) + pad - low) / cell_m).astype(int) + 1
    image = np.full((size[1], size[0]), 255, np.uint8)
    cells = np.round((live - low) / cell_m).astype(int)
    image[cells[:, 1], cells[:, 0]] = 0
    distance = np.minimum(cv2.distanceTransform(image, cv2.DIST_L2, 5) * cell_m, cap_m)

    def costs(yaw, xs, ys):
        c, s = np.cos(yaw), np.sin(yaw)
        turned = reference @ np.array([[c, s], [-s, c]])  # rows: R(yaw) @ point
        cols = np.round((turned[:, 0][None, None] + xs[:, None, None] - low[0]) / cell_m).astype(int)
        rows = np.round((turned[:, 1][None, None] + ys[None, :, None] - low[1]) / cell_m).astype(int)
        d = distance[np.clip(rows, 0, size[1] - 1), np.clip(cols, 0, size[0] - 1)]
        return d.mean(-1), d

    best = (np.inf, None)
    centre, steps, spans = np.zeros(3), np.array([.02, .02, np.deg2rad(1)]), np.asarray(reach, float)
    for _ in range(3):  # coarse grid, then twice 4x finer around the best
        xs = centre[0] + np.arange(-spans[0], spans[0] + 1e-9, steps[0])
        ys = centre[1] + np.arange(-spans[1], spans[1] + 1e-9, steps[1])
        for yaw in centre[2] + np.arange(-spans[2], spans[2] + 1e-9, steps[2]):
            cost, _ = costs(yaw, xs, ys)
            i, j = np.unravel_index(np.argmin(cost), cost.shape)
            if cost[i, j] < best[0]:
                best = (cost[i, j], np.array([xs[i], ys[j], yaw]))
        centre, spans, steps = best[1], steps * 2, steps / 4
    pose = best[1]
    _, d = costs(pose[2], pose[:1], pose[1:2])
    return tuple(map(float, pose)), float((d.reshape(-1) < inlier_m).mean())


def body_mask(shape, camera: HeadCamera, body_points, radius_m=.15):
    """The pixels where the robot's own grippers and arms appear: they move with the head, not with the scene.

    Around each gripper (base frame) a disc of radius_m at its distance, joined to the bottom edge of the image,
    where the arm comes in from. Unlike exclude_points, this does not depend on the depth of those pixels, which
    network depth often smears onto the floor behind them.
    """
    height, width = shape
    mask = np.zeros(shape, np.uint8)
    uv, z = camera.to_pixels(np.asarray(body_points, dtype=float).reshape(-1, 3))
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for (u, v), depth in zip(uv, z):
        if not np.isfinite(u) or depth <= .05:
            continue
        rx, ry = radius_m * camera.fx / depth, radius_m * camera.fy / depth
        disc = np.column_stack([u + rx * np.cos(angles), v + ry * np.sin(angles)])
        bottom = np.array([[u - rx, height - 1 + ry], [u + rx, height - 1 + ry]])
        hull = cv2.convexHull(np.round(np.vstack([disc, bottom])).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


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
