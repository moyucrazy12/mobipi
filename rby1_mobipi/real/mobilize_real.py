r"""Mobi-pi base-pose selection for the real RB-Y1 (proof of concept).

Given a reference head image (the first frame of a policy demo), search base
poses (x, y, yaw) in the nav2 ``map`` frame with Mobi-pi's Bayesian
optimisation. Every candidate is rendered from the real-world Gaussian splat
(trained on a map-aligned ``transforms.json``, see
real_robot/rby1_nav_ws/src/rby1_ros2_slam/scene_capture) and scored with the
usual Mobi-pi stages: collision (pc.ply + nav2 occupancy map) -> field of view
-> [optional object detection] -> DINO dense-feature similarity.

The result (``result.json``) holds the selected base_link pose and the matching
nav2 goal for ``base_footprint``. Send it with
``rby1_nav_ws/src/rby1_ros2_slam/mobilization/nav_goal.py go result.json``.

Run from the repository root in the ``mobipi`` env:

    python -m rby1_mobipi.real.mobilize_real \
        --scene-dir scene_data/robot_lab \
        --ref ../../real_robot/recordings/session_008/sequence_000 \
        --start-pose-json start_pose.json \
        --map-yaml ../../real_robot/rby1_nav_ws/src/rby1_ros2_slam/rby1_nav2/maps/robot_lab.yaml
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # codebase/mobipi
ENGIN = ROOT.parents[1]  # engin_proj
DEFAULT_URDF = ENGIN / "rby1-sdk/models/rby1a/urdf/model_v1.2.urdf"

# Demo posture = init_position in rby1-wbc/config/wbc_v2.yaml (constant across all demos).
DEMO_TORSO = [0.0, 0.791175, -1.1870, 0.395845, 0.0, 0.0]
DEMO_HEAD = [0.0, 0.872665]

# Head camera optical frame (OpenCV axes) in link_head_2: MobiPi sim guess,
# identical to scene_capture/record_anchors.py. Overridden by alignment.json.
SIM_HEAD_CAM_POS = [0.016982486, 0.021241971, 0.10]
SIM_HEAD_CAM_QUAT_WXYZ = [0.503507599548, 0.503582476482, -0.495691622991, -0.497166573167]
SIM_HEAD_CAM_FOVY_DEG = 68.645

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])

# nav2: base_footprint = base_link + 0.228 m forward (nav2_bringup static tf);
# local-costmap footprint polygon relative to base_footprint (nav2_params.yaml).
BASE_FOOTPRINT_OFFSET = 0.228
NAV2_FOOTPRINT = [[0.132, 0.34], [0.132, -0.34], [-0.568, -0.30], [-0.568, 0.30]]

IMG = 224


# ---------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------
def make_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def quat_wxyz_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_to_R(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def angle_wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def urdf_fk(urdf_path, base_link, tip_link, q: dict):
    """Forward kinematics base_link -> tip_link from a URDF (revolute/prismatic/fixed)."""
    root = ET.parse(urdf_path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], tip_link
    while link != base_link:
        if link not in by_child:
            raise ValueError(f"{tip_link} is not below {base_link} in {urdf_path}")
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    T = np.eye(4)
    for j in reversed(chain):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0").split() if o is not None else [0, 0, 0])]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0").split() if o is not None else [0, 0, 0])]
        T = T @ make_T(rpy_to_R(*rpy), xyz)
        jtype, name = j.get("type"), j.get("name")
        if jtype in ("revolute", "continuous", "prismatic"):
            ax = j.find("axis")
            axis = [float(v) for v in (ax.get("xyz").split() if ax is not None else [1, 0, 0])]
            val = float(q.get(name, 0.0))
            if jtype == "prismatic":
                T = T @ make_T(t=np.asarray(axis) * val)
            else:
                T = T @ make_T(axis_angle_to_R(axis, val))
    return T


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def _resize224(img):
    import cv2

    if img.shape[:2] != (IMG, IMG):
        img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return img


@contextlib.contextmanager
def _numpy2_pickle_compat():
    """rby1-wbc recordings are pickled with numpy 2 (``numpy._core``); the mobipi
    env runs numpy 1.x. Alias the module names *only while unpickling*: leaving
    them in sys.modules makes sklearn/skopt extensions take the numpy-2 path and crash."""
    import sys

    if "numpy._core" in sys.modules or hasattr(np, "_core"):
        yield
        return
    import numpy.core
    import numpy.core.multiarray
    import numpy.core.numeric

    aliases = {"numpy._core": numpy.core, "numpy._core.multiarray": numpy.core.multiarray,
               "numpy._core.numeric": numpy.core.numeric}
    sys.modules.update(aliases)
    try:
        yield
    finally:
        for k in aliases:
            sys.modules.pop(k, None)


def load_reference(path: Path, color_order: str):
    """Return (rgb uint8 224x224x3, joint dict or None, obs dict or None)."""
    import cv2

    path = Path(path).expanduser()
    if path.is_dir():
        cands = sorted(path.glob("sequence_*.npz"))
        if not cands:
            raise FileNotFoundError(f"no sequence_*.npz in {path}")
        path = cands[0]
    if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return _resize224(bgr[..., ::-1].copy()), None, None

    data = np.load(path, allow_pickle=True)
    if "arr_0" in data.files and "trajectory_metadata" in data.files:  # rby1-wbc demo sequence
        with _numpy2_pickle_compat():
            sample = data["arr_0"][0]
            meta = data["trajectory_metadata"]
        sample = sample.item() if getattr(sample, "shape", None) == () else sample
        obs = sample["obs"]
        frame = np.load(path.parent / obs["head_rgb"])["frame"]
        meta = meta.item() if getattr(meta, "shape", None) == () else meta
        names = list(meta.get("joint_names", []))
        jp = np.asarray(obs.get("joint_pos"), float) if obs.get("joint_pos") is not None else None
        joints = dict(zip(names, jp.tolist())) if (jp is not None and len(names) == len(jp)) else None
        rgb = frame[..., ::-1] if color_order == "bgr" else frame
        return _resize224(np.ascontiguousarray(rgb)), joints, obs
    for key in ("frame", "rgb", "image"):
        if key in data.files:
            frame = data[key]
            rgb = frame[..., ::-1] if (color_order == "bgr" and key != "rgb") else frame
            return _resize224(np.ascontiguousarray(rgb).astype(np.uint8)), None, None
    raise ValueError(f"don't know how to read a reference image from {path}")


def load_full_intrinsics(args, scene_dir: Path):
    """(fx, fy, cx, cy, w, h, source) of the head camera at some native resolution."""
    if args.intrinsics_json:
        d = json.loads(Path(args.intrinsics_json).read_text())
        d = d.get("intrinsics", d)
        return (float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]),
                float(d["w"]), float(d["h"]), args.intrinsics_json)
    tf = scene_dir / "transforms.json"
    if tf.exists():
        meta = json.loads(tf.read_text())
        robot = [f for f in meta["frames"] if "images/robot/" in f["file_path"] and "fl_x" in f]
        if robot:
            f = robot[0]
            return (f["fl_x"], f["fl_y"], f["cx"], f["cy"], f["w"], f["h"], "transforms.json robot frames (COLMAP)")
    al = scene_dir / "alignment.json"
    if al.exists():
        for sess in json.loads(al.read_text()).get("robot_sessions", []):
            m = Path(sess).expanduser() / "meta.json"
            if m.exists():
                d = json.loads(m.read_text()).get("intrinsics")
                if d:
                    return (float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]),
                            float(d["w"]), float(d["h"]), str(m))
    return None


def demo_intrinsics(args, scene_dir: Path):
    """Pinhole intrinsics of the 224x224 demo image."""
    full = load_full_intrinsics(args, scene_dir)
    if full is None:
        f = IMG / (2 * math.tan(math.radians(SIM_HEAD_CAM_FOVY_DEG) / 2))
        print(f"[intr] WARNING: no real intrinsics found, using the sim fovy {SIM_HEAD_CAM_FOVY_DEG} deg")
        return dict(w=IMG, h=IMG, fl_x=f, fl_y=f, cx=IMG / 2, cy=IMG / 2), "sim fovy"
    fx, fy, cx, cy, w, h, src = full
    # same sensor/FOV at the demo stream resolution (ZED modes share the field of view)
    W, H = args.demo_resolution
    fx, cx = fx * W / w, cx * W / w
    fy, cy = fy * H / h, cy * H / h
    if args.image_mapping == "resize":  # whole frame squashed to 224x224
        intr = dict(w=IMG, h=IMG, fl_x=fx * IMG / W, fl_y=fy * IMG / H, cx=cx * IMG / W, cy=cy * IMG / H)
    else:  # centre square crop, then resize
        s = min(W, H)
        ox, oy = (W - s) / 2, (H - s) / 2
        k = IMG / s
        intr = dict(w=IMG, h=IMG, fl_x=fx * k, fl_y=fy * k, cx=(cx - ox) * k, cy=(cy - oy) * k)
    return {k: float(v) for k, v in intr.items()}, src


def load_T_head_cam(args, scene_dir: Path):
    for p in ([args.cam_offset] if args.cam_offset else []) + [str(scene_dir / "alignment.json")]:
        if p and Path(p).exists():
            d = json.loads(Path(p).read_text())
            if "T_head_cam" in d:
                return np.asarray(d["T_head_cam"], float), p
    return make_T(quat_wxyz_to_R(SIM_HEAD_CAM_QUAT_WXYZ), SIM_HEAD_CAM_POS) @ CV_TO_GL, "sim guess"


def load_start_pose(args):
    if args.start_pose is not None:
        return np.asarray(args.start_pose, float)
    if args.start_pose_json:
        d = json.loads(Path(args.start_pose_json).read_text())
        d = d.get("pose_base_link", d)
        return np.array([d["x"], d["y"], d["yaw"]], float)
    return None


# ---------------------------------------------------------------------------
# nav2 occupancy map
# ---------------------------------------------------------------------------
class OccupancyMap:
    def __init__(self, yaml_path):
        import cv2
        import yaml

        y = yaml.safe_load(Path(yaml_path).read_text())
        img_path = Path(y["image"])
        if not img_path.is_absolute():
            img_path = Path(yaml_path).parent / img_path
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(img_path)
        self.img = img
        self.res = float(y["resolution"])
        self.origin = np.asarray(y["origin"][:2], float)
        occ = img.astype(np.float64) / 255.0 if y.get("negate", 0) else (255.0 - img) / 255.0
        self.free = (occ < float(y.get("free_thresh", 0.25))) & (img != 205)  # 205 = map_saver "unknown"
        self.h, self.w = img.shape
        # distance [m] from every cell to the nearest non-free cell
        self.dist = cv2.distanceTransform(self.free.astype(np.uint8), cv2.DIST_L2, 5) * self.res

    def world_to_cell(self, xy):
        col = np.floor((xy[..., 0] - self.origin[0]) / self.res).astype(int)
        row = self.h - 1 - np.floor((xy[..., 1] - self.origin[1]) / self.res).astype(int)
        return row, col

    def free_bounds(self, start_xy=None, margin=0.0):
        """Bounding box of the connected free region containing start_xy (else the largest)."""
        import cv2

        n, labels, stats, _ = cv2.connectedComponentsWithStats(self.free.astype(np.uint8), connectivity=8)
        label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if start_xy is not None:
            r, c = self.world_to_cell(np.asarray(start_xy, float))
            if 0 <= r < self.h and 0 <= c < self.w and labels[r, c] > 0:
                label = int(labels[r, c])
        rows, cols = np.nonzero(labels == label)
        xs = self.origin[0] + (cols + 0.5) * self.res
        ys = self.origin[1] + (self.h - 1 - rows + 0.5) * self.res
        return xs.min() + margin, xs.max() - margin, ys.min() + margin, ys.max() - margin

    def extent(self):
        return [self.origin[0], self.origin[0] + self.w * self.res,
                self.origin[1], self.origin[1] + self.h * self.res]


def footprint_samples(polygon, offset, step):
    """Points covering the footprint polygon (interior + edges), in the base_link frame."""
    from matplotlib.path import Path as MplPath

    poly = np.asarray(polygon, float)
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, step), np.arange(lo[1], hi[1] + 1e-9, step))
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    inside = grid[MplPath(poly).contains_points(grid)]
    edges = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        edges.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    pts = np.concatenate([inside] + edges)
    pts[:, 0] += offset  # base_footprint is `offset` ahead of base_link
    return pts


class OccupancyMapVacancy:
    """Footprint (+clearance) of a base_link pose must lie on free map cells."""

    def __init__(self, occ: OccupancyMap, polygon, offset, clearance):
        self.occ, self.clearance = occ, clearance
        self.pts = footprint_samples(polygon, offset, occ.res / 2)

    def check(self, poses_np):
        x, y, yaw = poses_np[:, 0:1], poses_np[:, 1:2], poses_np[:, 2:3]
        c, s = np.cos(yaw), np.sin(yaw)
        px = x + c * self.pts[None, :, 0] - s * self.pts[None, :, 1]
        py = y + s * self.pts[None, :, 0] + c * self.pts[None, :, 1]
        row, col = self.occ.world_to_cell(np.stack([px, py], -1))
        inside = (row >= 0) & (row < self.occ.h) & (col >= 0) & (col < self.occ.w)
        d = np.zeros_like(px)
        d[inside] = self.occ.dist[row[inside], col[inside]]
        return np.all(inside & (d >= self.clearance), axis=1)


class CombinedVacancy:
    """Drop-in replacement for HybridDistribution.k_col (same compute_score signature)."""

    def __init__(self, pc_vacancy=None, map_vacancy=None):
        self.pc_vacancy, self.map_vacancy = pc_vacancy, map_vacancy

    def compute_score(self, rendered_images, edited_rendered_images, poses, numpy=False,
                      robot_size=None, collision_threshold_multiplier=0.5):
        import torch

        poses_np = poses if numpy else poses.detach().cpu().numpy()
        ok = np.ones(len(poses_np), dtype=bool)
        if self.pc_vacancy is not None:
            ok &= np.asarray(self.pc_vacancy.compute_score(
                None, None, poses_np, numpy=True,
                collision_threshold_multiplier=collision_threshold_multiplier), dtype=bool)
        if self.map_vacancy is not None:
            ok &= self.map_vacancy.check(poses_np)
        return ok if numpy else torch.tensor(ok, device=poses.device)


# ---------------------------------------------------------------------------
def find_scene_run(scene_dir: Path, step: int):
    ckpts = sorted(scene_dir.glob(f"model/**/nerfstudio_models/step-{step:09d}.ckpt"))
    if not ckpts:
        ckpts = sorted(scene_dir.glob("model/**/nerfstudio_models/step-*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"no nerfstudio checkpoint under {scene_dir}/model")
        print(f"[scene] step {step} not found, using {ckpts[-1].name}")
    return ckpts[-1].parent.parent


def patch_scene_model_relocation(scene_dir: Path):
    """Make SceneModel find the data/checkpoint for any nerfstudio output layout
    (model/<method>/<ts> as well as model/<experiment>/<method>/<ts>)."""
    from mobipi.scene_model.scene_model import SceneModel

    def _relocate(self, config):
        run_dir = Path(self.ckpt_dir).resolve()
        config.output_dir = run_dir.parent.parent
        config.experiment_name = ""
        config.method_name = run_dir.parent.name
        config.timestamp = run_dir.name
        config.data = scene_dir
        config.pipeline.datamanager.data = scene_dir
        return config

    SceneModel._relocate_config = _relocate


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", type=Path, required=True,
                   help="map-aligned scene: transforms.json, pc.ply, model/ (and alignment.json)")
    p.add_argument("--scene-model-step", type=int, default=29999)
    p.add_argument("--ref", type=Path, nargs="+", required=True,
                   help="reference image(s): demo sequence dir / sequence_*.npz, .npz with 'frame', or png/jpg")
    p.add_argument("--ref-color-order", choices=["bgr", "rgb"], default="bgr",
                   help="channel order of .npz frames (rby1-wbc recordings are BGR)")
    # robot / camera
    p.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    p.add_argument("--q-torso", type=float, nargs=6, default=None, help="override torso_0..5 [rad]")
    p.add_argument("--q-head", type=float, nargs=2, default=None, help="override head_0, head_1 [rad]")
    p.add_argument("--cam-offset", default="", help="json with 4x4 T_head_cam (default: <scene>/alignment.json)")
    p.add_argument("--intrinsics-json", default="", help="json with fx fy cx cy w h (e.g. anchor meta.json)")
    p.add_argument("--demo-resolution", type=int, nargs=2, default=[672, 376],
                   help="head stream resolution the 224x224 demo images were made from (ZED WVGA)")
    p.add_argument("--image-mapping", choices=["resize", "crop"], default="resize",
                   help="how the demo stream became 224x224: squash-resize or centre-crop+resize")
    p.add_argument("--robot-mask", type=Path, default=None,
                   help="optional mask png (white = robot) - composites the reference's robot pixels on renders")
    # search space
    p.add_argument("--start-pose", type=float, nargs=3, default=None, metavar=("X", "Y", "YAW"),
                   help="current base_link pose in map")
    p.add_argument("--start-pose-json", default="", help="output of nav_goal.py pose")
    p.add_argument("--bounds", type=float, nargs=4, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    p.add_argument("--map-yaml", default="", help="nav2 map (collision check, default bounds, plots)")
    p.add_argument("--map-clearance", type=float, default=0.10, help="[m] free space around the nav2 footprint")
    p.add_argument("--yaw-range-deg", type=float, default=180.0, help="yaw window centred on the start heading")
    p.add_argument("--check-fov-deg", type=float, default=75.0,
                   help="candidates must lie within this cone in front of the start pose (0 = off)")
    # scoring / optimisation (run.py defaults where sensible)
    p.add_argument("--num-init-samples", type=int, default=500)
    p.add_argument("--bo-num-samples", type=int, default=250)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--robot-size", type=float, default=0.44)
    p.add_argument("--collision-radius-scale", type=float, default=0.5)
    p.add_argument("--max-z", type=float, default=1.0)
    p.add_argument("--skip-pc-collision", action="store_true", help="don't use pc.ply for collision")
    p.add_argument("--detect-object", default="", help="enable MiniCPM-V-2 detection of this object (~8GB VRAM)")
    p.add_argument("--out", type=Path, default=None)
    return p


def main():
    args = parser().parse_args()
    if args.num_init_samples < 5 or args.num_init_samples % 5 or args.bo_num_samples % 5:
        raise SystemExit("--num-init-samples (>=5) and --bo-num-samples must be multiples of 5")
    scene_dir = args.scene_dir.expanduser().resolve()
    out = (args.out or ROOT / "logs/real_mobilization" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    (out / "refs").mkdir(parents=True, exist_ok=True)

    # ---- references --------------------------------------------------------
    refs, joints0, obs0 = [], None, None
    for i, r in enumerate(args.ref):
        rgb, joints, obs = load_reference(r, args.ref_color_order)
        refs.append(rgb)
        np.savez(out / "refs" / f"ep{i:03d}_t0000.npz", rgb=rgb)
        if i == 0:
            joints0, obs0 = joints, obs
    print(f"[ref] {len(refs)} reference image(s) -> {out / 'refs'}")

    # ---- head camera relative to base_link ---------------------------------
    q = {f"torso_{i}": v for i, v in enumerate(DEMO_TORSO)} | {f"head_{i}": v for i, v in enumerate(DEMO_HEAD)}
    q_src = "wbc_v2 init_position"
    if joints0:
        q.update({k: joints0[k] for k in q if k in joints0})
        q_src = f"first frame of {args.ref[0]}"
    if args.q_torso:
        q.update({f"torso_{i}": v for i, v in enumerate(args.q_torso)})
        q_src = "command line"
    if args.q_head:
        q.update({f"head_{i}": v for i, v in enumerate(args.q_head)})
        q_src = "command line"
    T_base_head = urdf_fk(args.urdf, "base", "link_head_2", q)
    T_head_cam, cam_src = load_T_head_cam(args, scene_dir)
    T_base_cam_gl = T_base_head @ T_head_cam @ CV_TO_GL
    pitch = math.degrees(math.asin(-np.clip(T_base_head[2, 0], -1, 1)))
    print(f"[fk] q from {q_src}: torso={np.round([q[f'torso_{i}'] for i in range(6)], 3).tolist()} "
          f"head={np.round([q['head_0'], q['head_1']], 3).tolist()}")
    print(f"[fk] link_head_2 in base: pos={np.round(T_base_head[:3, 3], 3).tolist()} pitch={pitch:.1f} deg")
    if obs0 is not None and obs0.get("head_ee_pos") is not None:
        bp = np.asarray(obs0.get("base_pose", [0, 0, 0]), float)
        print(f"[fk]   demo head_ee_pos={np.round(obs0['head_ee_pos'], 3).tolist()} "
              f"(WBC frame, base_pose={np.round(bp, 3).tolist()}) - should match up to the base offset")
    print(f"[cam] T_head_cam from {cam_src}; camera in base: pos={np.round(T_base_cam_gl[:3, 3], 3).tolist()}")

    intr, intr_src = demo_intrinsics(args, scene_dir)
    print(f"[intr] {args.image_mapping} from {intr_src}: "
          f"fx={intr['fl_x']:.1f} fy={intr['fl_y']:.1f} cx={intr['cx']:.1f} cy={intr['cy']:.1f}")

    # ---- search space --------------------------------------------------------
    start = load_start_pose(args)
    occ = OccupancyMap(args.map_yaml) if args.map_yaml else None
    if args.bounds:
        xmin, xmax, ymin, ymax = args.bounds
    elif occ is not None:
        xmin, xmax, ymin, ymax = occ.free_bounds(None if start is None else start[:2])
    else:
        import open3d as o3d

        pts = np.asarray(o3d.io.read_point_cloud(str(scene_dir / "pc.ply")).points)
        (xmin, ymin), (xmax, ymax) = np.percentile(pts[:, :2], 2, 0), np.percentile(pts[:, :2], 98, 0)
    floor_bounds = np.array([[xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]], float)
    if start is None:
        print("[pose] WARNING: no start pose -> FOV check off, full yaw range")
        heading, check_fov, yaw_half = 0.0, None, math.pi
    else:
        heading = float(start[2])
        check_fov = math.radians(args.check_fov_deg) if args.check_fov_deg > 0 else None
        yaw_half = math.radians(min(args.yaw_range_deg, 360.0)) / 2
    print(f"[space] x [{xmin:.2f}, {xmax:.2f}]  y [{ymin:.2f}, {ymax:.2f}]  "
          f"yaw {math.degrees(heading):.0f}+-{math.degrees(yaw_half):.0f} deg  start={start}")

    # ---- heavy imports / models --------------------------------------------
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required (splat rendering + DINO)")
    try:  # nerfstudio's torch.compile workers crash next to CUDA/gRPC threads (rby_sdk_sim fix)
        import torch._inductor.config as inductor_config

        inductor_config.compile_threads = 1
    except Exception:
        pass
    from mobipi.scene_model.scene_model import BatchSceneModel
    from mobipi.utils.encoder_utils import DinoDenseDescriptorEncoder
    from mobipi.utils.env_utils import compute_camera_extrinsics
    from mobipi.utils.opt_utils import optimize_pose_batch
    from mobipi.utils.score_utils import HybridDistribution

    encoder = DinoDenseDescriptorEncoder(device="cuda", model_name="vit_base_patch16_224_dino")
    distribution = HybridDistribution(
        {"data_dir": str(out / "refs"), "num_demos": len(refs)}, encoder,
        k=min(args.k, len(refs)), object_detection_model_name="openbmb/MiniCPM-V-2",
        ply_path=str(scene_dir / "pc.ply"), floor_fixture_bounds_2d=floor_bounds,
        robot_size=args.robot_size, max_z=args.max_z, image_size=IMG,
        skip_detection=not args.detect_object, buffer_workspace_boundary=False,
        collision_threshold_multiplier=args.collision_radius_scale,
    )
    distribution.set_obs_keys(["real"])
    if args.detect_object:
        distribution.set_object(args.detect_object)
    map_vac = (OccupancyMapVacancy(occ, NAV2_FOOTPRINT, BASE_FOOTPRINT_OFFSET, args.map_clearance)
               if occ is not None else None)
    distribution.k_col = CombinedVacancy(None if args.skip_pc_collision else distribution.k_col, map_vac)

    patch_scene_model_relocation(scene_dir)
    scene_run = find_scene_run(scene_dir, args.scene_model_step)
    print(f"[scene] {scene_run}")
    scene_model = BatchSceneModel(str(scene_run), [intr], camera_pose_frame="dataset")
    print("[scene] rendering camera poses in the transforms.json / Nav2 map frame")

    rel_p = torch.as_tensor(T_base_cam_gl[:3, 3], dtype=torch.float32, device="cuda")
    rel_R = torch.as_tensor(T_base_cam_gl[:3, :3], dtype=torch.float32, device="cuda")
    if args.robot_mask:
        import cv2

        m = cv2.imread(str(args.robot_mask), cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 127
        robot_masks = torch.as_tensor(m[None, ..., None], dtype=torch.float32, device="cuda")
        robot_images = torch.as_tensor(refs[0][None] / 255.0, dtype=torch.float32, device="cuda")
    else:
        robot_masks = torch.zeros((1, IMG, IMG, 1), device="cuda")
        robot_images = torch.zeros((1, IMG, IMG, 3), device="cuda")

    def render(pose):
        with torch.no_grad():
            pose = torch.as_tensor(pose, device="cuda", dtype=torch.float32)
            cam = compute_camera_extrinsics(pose, rel_p, rel_R)
            rendered = scene_model.render([cam], image_size=IMG).clamp(0, 1)
            return rendered, rendered * (1 - robot_masks) + robot_images * robot_masks

    base_pos = np.r_[start[:2], 0.0] if start is not None else np.zeros(3)

    def score(poses):
        values, _, _ = distribution.compute_score(
            [lambda pose=pose: render(pose) for pose in poses],
            torch.as_tensor(np.asarray(poses), device="cuda", dtype=torch.float32),
            base_pos=base_pos, base_heading=heading, check_fov=check_fov,
        )
        return values.detach().cpu().tolist(), {}

    bounds = [(xmin, xmax), (ymin, ymax), (heading - yaw_half, heading + yaw_half)]
    initial_samples = np.random.RandomState(args.seed * 10000).uniform(0, 1, (args.num_init_samples, 3))
    selected, history = optimize_pose_batch(
        score, bounds, algorithm="bayesian", base_estimator="ET", n_iterations=args.bo_num_samples // 5,
        initial_samples=initial_samples, normalize_data=True, track_info=True, batch_size=5,
        seed=args.seed * 10000, acq_func="LCB", acq_func_kwargs=dict(kappa=1.96),
    )
    poses = np.asarray(history["sampled_points"], float)
    scores = np.asarray(history["sampled_scores"], float)
    np.savez(out / "mobilization.npz", poses=poses, scores=scores)
    counts = {name: int((scores == v).sum()) for name, v in (("fov", -3), ("collision", -2), ("detection", -1))}
    print(f"[bo] {len(scores)} candidates, rejected: {counts}, positive: {int((scores > 0).sum())}")

    best_idx = int(np.argmax(scores))
    selected = poses[best_idx].copy()
    selected[2] = angle_wrap(selected[2])
    best = float(scores[best_idx])

    # ---- visualisations ----------------------------------------------------
    order = [i for i in np.argsort(-scores) if scores[i] > 0][:5]
    renders = [render(poses[i])[1][0].cpu().numpy() for i in order]
    plot_results(out, refs[0], renders, poses[order], scores[order], poses, scores, start, selected, occ,
                 (xmin, xmax, ymin, ymax))

    if not np.isfinite(scores).all() or best <= 0:
        raise SystemExit(f"no valid pose with a positive image score (best={best}); see {out}")

    goal = selected.copy()
    goal[0] += BASE_FOOTPRINT_OFFSET * math.cos(selected[2])
    goal[1] += BASE_FOOTPRINT_OFFSET * math.sin(selected[2])
    result = {
        "created": datetime.now().isoformat(),
        "frame_id": "map",
        "pose_base_link": dict(zip(("x", "y", "yaw"), map(float, selected))),
        "goal_base_footprint": dict(zip(("x", "y", "yaw"), map(float, goal))),
        "score": best,
        "start_pose_base_link": None if start is None else dict(zip(("x", "y", "yaw"), map(float, start))),
        "T_base_cam_gl": T_base_cam_gl.tolist(),
        "intrinsics_224": intr,
        "scene_run": str(scene_run),
        "camera_pose_frame": "dataset",
        "refs": [str(r) for r in args.ref],
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"\n[result] base_link  x={selected[0]:.3f} y={selected[1]:.3f} yaw={math.degrees(selected[2]):.1f} deg"
          f"   score={best:.4f}")
    print(f"[result] nav2 goal (base_footprint) x={goal[0]:.3f} y={goal[1]:.3f}")
    print(f"[result] {out / 'result.json'}\n         check best_vs_ref.png and topdown.png, then on the robot:")
    print(f"  python3 mobilization/nav_goal.py go {out / 'result.json'}")


def plot_results(out, ref, renders, top_poses, top_scores, poses, scores, start, selected, occ, box):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 1 + len(renders)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.3))
    axes = np.atleast_1d(axes)
    axes[0].imshow(ref)
    axes[0].set_title("reference (demo)")
    for ax, img, p, s in zip(axes[1:], renders, top_poses, top_scores):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(f"{s:.3f}\n({p[0]:.2f}, {p[1]:.2f}, {math.degrees(p[2]):.0f}deg)", fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "best_vs_ref.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 8))
    if occ is not None:
        ax.imshow(occ.img, cmap="gray", extent=occ.extent(), origin="upper")
    bad = scores <= 0
    ax.scatter(poses[bad, 0], poses[bad, 1], s=3, c="lightgray", label="rejected")
    sc = ax.scatter(poses[~bad, 0], poses[~bad, 1], s=8, c=scores[~bad], cmap="viridis")
    if (~bad).any():
        fig.colorbar(sc, ax=ax, shrink=0.7, label="DINO score")

    def arrow(p, color, label):
        ax.arrow(p[0], p[1], 0.4 * math.cos(p[2]), 0.4 * math.sin(p[2]), width=0.04, color=color, label=label)

    if start is not None:
        arrow(start, "tab:blue", "start (base_link)")
    arrow(selected, "tab:red", "selected (base_link)")
    fp = np.asarray(NAV2_FOOTPRINT + [NAV2_FOOTPRINT[0]], float)
    fp[:, 0] += BASE_FOOTPRINT_OFFSET
    c, s = math.cos(selected[2]), math.sin(selected[2])
    ax.plot(selected[0] + c * fp[:, 0] - s * fp[:, 1], selected[1] + s * fp[:, 0] + c * fp[:, 1], "r-", lw=1)
    xmin, xmax, ymin, ymax = box
    ax.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], "k--", lw=0.8, label="search box")
    ax.set_xlim(xmin - 1, xmax + 1)
    ax.set_ylim(ymin - 1, ymax + 1)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("map x [m]")
    ax.set_ylabel("map y [m]")
    fig.savefig(out / "topdown.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {out / 'best_vs_ref.png'}, {out / 'topdown.png'}")


if __name__ == "__main__":
    main()
