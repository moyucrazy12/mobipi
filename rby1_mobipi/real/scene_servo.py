"""Live, read-only: where the base has to go to see what the demo saw, from the head RGB-D.

Compares each head frame of the camera server with the first frame of a demo recording (scene_registration)
and prints the goal and the turn-drive-turn that would reach it. Nothing moves: it reads the camera only.
The head and torso have to be in the demo's posture (the pipeline's demo_pose step, or --move-to-posture of
live_servo), as the demo's head pose is used for the live frames too.

  python -m rby1_mobipi.real.scene_servo --demo RECORDING --camera-zmq localhost:5555

Offline, on the live frames a scene_drive run saved (look_*_frames.npz in its output folder):

  python -m rby1_mobipi.real.scene_servo --demo RECORDING --replay DRIVE_FOLDER/look_*_frames.npz --save
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep
from zipfile import ZipFile

import cv2
import numpy as np

from rby1_mobipi.paths import experiment_root
from rby1_mobipi.real.refinement import read_wbc_array
from rby1_mobipi.real.scene_registration import (
    HeadCamera, SceneRegistration, body_mask, odometry_to_base, table_mask, table_outline, table_surface,
    turn_drive_turn)

# What the demo features may come from: "table", the table the task is on and what stands on it (default), or
# "scene", everything but the robot's arms (the room around the table changes between days).
ANCHORS = ("table", "scene")


# The head camera: a ZED (factory calibration /usr/local/zed/settings/SN35663851.conf on the Jetson), rectified
# left view, squashed to 224x224 by the camera server (no crop). By its resolution setting in the camera config:
# "720" (robot_bringup.sh, camera_sources_v1.yaml, NEURAL depth in mm): LEFT_CAM_HD at 1280x720, and
# "WVGA" (camera_sources.yaml, no depth): LEFT_CAM_VGA at 672x376, each scaled to 224x224.
HEAD_INTRINSICS_224 = {
    "720": (532.795 * 224 / 1280, 532.805 * 224 / 720, 649.36 * 224 / 1280, 369.37 * 224 / 720),
    "WVGA": (266.3975 * 224 / 672, 266.4025 * 224 / 376, 340.18 * 224 / 672, 192.18425 * 224 / 376),
}


def recording_npz(path: Path) -> Path:
    if path.is_file():
        return path
    archives = sorted(p for p in path.glob("*.npz") if not p.name.startswith("frame_"))
    if len(archives) != 1:
        raise FileNotFoundError(f"expected one recording .npz in {path}, found {len(archives)}")
    return archives[0]


def load_demo_frame(path: Path, depth_scale=.001, bgr=True):
    """RGB, depth [m] and observation of the first frame of a trusted WBC recording."""
    path = recording_npz(path)
    with ZipFile(path) as archive:
        obs = read_wbc_array(archive, "arr_0")[0]["obs"]
    with np.load(path.parent / obs["head_rgb"], allow_pickle=False) as frame:
        rgb = frame["frame"][..., :3]
    with np.load(path.parent / obs["head_depth"], allow_pickle=False) as frame:
        depth = frame["frame"].reshape(rgb.shape[:2]).astype(np.float32) * depth_scale
    return np.ascontiguousarray(rgb[..., ::-1] if bgr else rgb), depth, obs


def demo_registration(rgb, depth, obs, intrinsics, live_intrinsics=None, anchor="table"):
    """The registration of a demo's first frame, without the robot's arms and, by default, only on the table.

    Returns (registration, mask of the demo pixels it may use, table height [m] or None). Raises ValueError when
    the anchor is "table" and the demo's depth shows no table.
    """
    if anchor not in ANCHORS:
        raise ValueError(f"anchor {anchor!r}, expected one of {ANCHORS}")
    camera = HeadCamera.from_recording(intrinsics, obs)
    grippers = odometry_to_base([obs["left_ee_pos"], obs["right_ee_pos"]], obs["base_pose"])
    arms = body_mask(depth.shape, camera, grippers)
    mask, table_height, outline = ~arms, None, {}
    if anchor == "table":
        table, table_height = table_mask(depth, camera)
        if table is None:
            raise ValueError("no table found in the demo's depth: use the anchor 'scene'")
        mask &= table
        surface, _ = table_surface(depth, camera)
        outline = {"outline": table_outline(surface, camera, table_height, arms), "outline_height": table_height,
                   "ignore": arms}
    registration = SceneRegistration(rgb, depth, camera, mask=mask, exclude_points=grippers,
                                     live_camera=camera.with_intrinsics(live_intrinsics or intrinsics), **outline)
    return registration, mask, table_height


def mask_image(rgb, mask, keypoints=()):
    """The demo frame (RGB) with the part the registration leaves out darkened and its features as dots."""
    canvas = rgb[..., ::-1].copy()
    canvas[~mask] //= 3
    canvas = cv2.resize(canvas, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for u, v in np.asarray(keypoints).reshape(-1, 2):
        cv2.circle(canvas, (int(round(2 * u)), int(round(2 * v))), 2, (0, 200, 0), -1)
    return canvas


def save_frames(path: Path, frames):
    """Live (rgb, depth or None) frames as one .npz, for FrameReplay."""
    rgb = np.stack([f[0] for f in frames]) if frames else np.zeros((0, 224, 224, 3), np.uint8)
    has_depth = bool(frames) and all(f[1] is not None for f in frames)
    depth = np.stack([f[1] for f in frames]).astype(np.float32) if has_depth else np.zeros(0, np.float32)
    np.savez_compressed(path, rgb=rgb, depth=depth, has_depth=has_depth)


class FrameReplay:
    """Saved live frames (save_frames) in place of the camera server; read() gives None after the last one."""

    def __init__(self, paths):
        self.frames = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                depths = list(data["depth"]) if bool(data["has_depth"]) else [None] * len(data["rgb"])
                self.frames += list(zip(data["rgb"], depths))
        self.index = 0

    @property
    def exhausted(self):
        return self.index >= len(self.frames)

    def read(self):
        if self.exhausted:
            return None
        self.index += 1
        return self.frames[self.index - 1]

    def close(self):
        pass


def intrinsics_from_json(path: Path, image_size=(224, 224)):
    """fx, fy, cx, cy for the image size, from a calibration {"K", "size": [h, w]} (as inspect_recording reads)."""
    calibration = json.loads(Path(path).read_text())
    k = np.asarray(calibration["K"], dtype=float)
    height, width = calibration.get("size", image_size)
    sx, sy = image_size[1] / width, image_size[0] / height
    return k[0, 0] * sx, k[1, 1] * sy, k[0, 2] * sx, k[1, 2] * sy


def describe(segments) -> str:
    if not segments:
        return "stay"
    return ", ".join(f"drive {value * 100:+.1f} cm" if kind == "drive" else f"turn {np.rad2deg(value):+.1f} deg"
                     for kind, value in segments)


class ZmqRgbd:
    """Head RGB and depth of the lab camera server, in one request."""

    def __init__(self, address, rgb_stream="head_rgb", depth_stream="head_depth", depth_scale=.001, timeout_s=1.):
        import zmq

        self.zmq, self.address, self.timeout_s = zmq, address, timeout_s
        self.rgb_stream, self.depth_stream, self.depth_scale = rgb_stream, depth_stream, depth_scale
        self.context, self.socket = zmq.Context(), None

    def _connect(self):
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(self.zmq.REQ)
        self.socket.setsockopt(self.zmq.LINGER, 0)
        self.socket.connect(f"tcp://{self.address}")

    def read(self):
        """(rgb, depth [m] or None without a depth stream), or None when the server does not answer in time."""
        if self.socket is None:
            self._connect()
        self.socket.send_pyobj({"type": "init"})
        if not self.socket.poll(int(1000 * self.timeout_s)):
            self._connect()
            return None
        reply = self.socket.recv_pyobj()
        if not isinstance(reply, dict) or reply.get("type") == "error":
            raise ValueError(f"Camera server error: {reply.get('msg') if isinstance(reply, dict) else reply!r}")
        rgb, depth = reply.get(self.rgb_stream), reply.get(self.depth_stream)
        if not isinstance(rgb, np.ndarray):
            raise ValueError(f"Camera server has no {self.rgb_stream!r} image (it has {sorted(reply)})")
        rgb = np.ascontiguousarray(rgb[..., :3])
        if not isinstance(depth, np.ndarray):  # the goal only needs the demo's depth
            return rgb, None
        return rgb, depth.reshape(rgb.shape[:2]).astype(np.float32) * self.depth_scale

    def close(self):
        if self.socket is not None:
            self.socket.close(linger=0)
        self.context.term()


def match_image(reference_rgb, live_rgb, estimate):
    """Side by side, matches in green (inliers) and red."""
    canvas = np.hstack([reference_rgb, live_rgb])[..., ::-1].copy()
    width = reference_rgb.shape[1]
    for (a, b), inlier in zip(zip(estimate.reference_uv, estimate.live_uv), estimate.inlier_mask):
        cv2.line(canvas, tuple(np.round(a).astype(int)), (int(round(b[0])) + width, int(round(b[1]))),
                 (0, 200, 0) if inlier else (0, 0, 220), 1)
    return cv2.resize(canvas, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", type=Path, required=True, help="WBC recording folder or .npz (trusted)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera-zmq", metavar="HOST:PORT")
    source.add_argument("--replay", type=Path, nargs="+", metavar="NPZ",
                        help="live frames saved by scene_drive (look_*_frames.npz) instead of the camera")
    parser.add_argument("--anchor", choices=ANCHORS, default="table",
                        help="demo features from the table only (default) or the whole scene; never the arms")
    parser.add_argument("--demo-camera", choices=tuple(HEAD_INTRINSICS_224), default="720",
                        help="ZED resolution the demo was recorded with")
    parser.add_argument("--live-camera", choices=tuple(HEAD_INTRINSICS_224), default="720",
                        help="ZED resolution of the running camera server")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--intrinsics-json", type=Path, help='head camera calibration {"K", "size"}')
    calibration.add_argument("--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"),
                             help="of the 224x224 head image, demo and live (instead of the ZED settings)")
    parser.add_argument("--depth-scale", type=float, default=.001, help="depth units to m, of demo and server")
    parser.add_argument("--wbc-color", choices=("bgr", "rgb"), default="bgr", help="color order of the demo")
    parser.add_argument("--period", type=float, default=1., help="[s] between estimates")
    parser.add_argument("--count", type=int, default=0, help="estimates before exiting, 0: until Ctrl+C")
    parser.add_argument("--save", action="store_true", help="also save match images and estimates")
    args = parser.parse_args()

    rgb, depth, obs = load_demo_frame(args.demo, args.depth_scale, args.wbc_color == "bgr")
    given = (intrinsics_from_json(args.intrinsics_json, rgb.shape[:2]) if args.intrinsics_json
             else tuple(args.intrinsics) if args.intrinsics else None)
    intrinsics = given or HEAD_INTRINSICS_224[args.demo_camera]
    live_intrinsics = given or HEAD_INTRINSICS_224[args.live_camera]
    registration, mask, table_height = demo_registration(rgb, depth, obs, intrinsics, live_intrinsics, args.anchor)
    table = f", table at {table_height:.2f} m" if table_height is not None else ""
    print(f"Demo {args.demo}: {len(registration.keypoints)} keypoints ({args.anchor}{table}); intrinsics demo "
          f"{', '.join(f'{v:.1f}' for v in intrinsics)}, live {', '.join(f'{v:.1f}' for v in live_intrinsics)}")
    output = experiment_root() / "VisualServoing" / f"scene_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if args.save:
        output.mkdir(parents=True)
        cv2.imwrite(str(output / "reference.png"), mask_image(rgb, mask, registration.keypoints))
    source = FrameReplay(args.replay) if args.replay else ZmqRgbd(args.camera_zmq, depth_scale=args.depth_scale)
    period = 0. if args.replay else args.period
    records = []
    try:
        i = 0
        while not args.count or i < args.count:
            start = monotonic()
            frame = source.read()
            if frame is None:
                if args.replay:
                    break
                print("Camera reply timed out")
                continue
            live_rgb, live_depth = frame
            estimate = registration.estimate(live_rgb, live_depth)
            if estimate.goal is None:
                print(f"[{i}] no estimate: {estimate.inliers} of {estimate.matches} matches agree")
            else:
                x, y, yaw = estimate.goal
                print(f"[{i}] goal x {x * 100:+6.1f} cm  y {y * 100:+6.1f} cm  yaw {np.rad2deg(yaw):+5.1f} deg"
                      f"  ({estimate.inliers}/{estimate.matches}, rms {estimate.rms_px:.1f} px)"
                      f"  -> {describe(turn_drive_turn(x, y, yaw))}")
            if args.save:
                cv2.imwrite(str(output / f"match_{i:03d}.png"), match_image(rgb, live_rgb, estimate))
                records.append({"goal": estimate.goal, "matches": estimate.matches, "inliers": estimate.inliers,
                                "rms_px": estimate.rms_px})
            i += 1
            sleep(max(0., period - (monotonic() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if args.save:
            (output / "estimates.json").write_text(json.dumps(
                {"demo": str(args.demo), "anchor": args.anchor, "intrinsics": intrinsics, "estimates": records},
                indent=2))
            print(f"Saved {output}")


if __name__ == "__main__":
    main()
