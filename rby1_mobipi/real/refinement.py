"""Hardware-independent post-arrival image refinement and measured calibration."""

from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import pickle
from time import monotonic
from zipfile import ZipFile

import cv2
import numpy as np

from rby1_mobipi.experiments.image_registration import Registration, bounded_correction
from rby1_mobipi.real.cube_detection import CUBE_COLORS, CubeColorDetector, align_cube
from rby1_mobipi.real.cube_registration import CubeRegistration

SIZE = 224
HEAD = ("head_0", "head_1")
TORSO = tuple(f"torso_{i}" for i in range(6))
HARD_LIMITS = np.array([.01, np.deg2rad(2.)])
MAX_PROBE_RMSE_PX = 1.5
MOTION_FAULTS = frozenset({"stop_unverified", "motion_unverified", "motion_out_of_bounds"})


@dataclass
class Reference:
    rgb: np.ndarray
    joints: dict
    roi: tuple[int, int, int, int]
    cube_seed: tuple[int, int] | None = None
    detector: CubeColorDetector | None = None
    cube_target: dict | None = None
    source_path: str | None = None

    @property
    def is_cube(self):
        return self.cube_seed is not None or self.detector is not None

    @property
    def flow_size(self):
        return 2 if self.is_cube else 10

    def matcher(self):
        if self.detector is not None:
            return partial(align_cube, self.detector, self.cube_target)
        if self.cube_seed is not None:
            return CubeRegistration(self.rgb, self.roi, self.cube_seed).align
        registration = Registration(self.rgb, self.roi)
        return lambda image: registration.align(image, "ransac")

    @property
    def key(self):
        parameters = json.dumps([self.joints, self.roi], sort_keys=True).encode()
        if self.cube_seed is not None:
            parameters += json.dumps(["cube_color_centroid_v1", self.cube_seed]).encode()
        if self.detector is not None:
            parameters += json.dumps(["cube_detection_v1", self.detector.key, self.cube_target],
                                     sort_keys=True).encode()
        return sha256(self.rgb.tobytes() + parameters).hexdigest()


def preprocess(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("Expected uint8 RGB")
    return cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def load_reference(path, roi, trusted_wbc=False, wbc_bgr=True, image_joints=None, *, cube_seed=None):
    """Reuse the WBC recorder's first-observation schema or a named, plain NPZ export."""
    if image_joints is not None:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read reference image {path}")
        rgb = image[..., ::-1]
        named = json.loads(image_joints.read_text())
        names, positions = named.keys(), named.values()
    else:
        rgb, names, positions = load_npz_reference(path, trusted_wbc, wbc_bgr)
    return reference_from_frame(rgb, names, positions, roi, str(path), cube_seed)


def reference_from_frame(rgb, names, positions, roi, source_path, cube_seed=None):
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError("Reference joint names and positions do not correspond")
    available = dict(zip(names, positions))
    required = HEAD + TORSO
    if any(name not in available or not np.isfinite(available[name]) for name in required):
        raise ValueError("Reference needs recorded head and torso joint positions")
    x, y, w, h = roi
    if x < 0 or y < 0 or w < 48 or h < 48 or x + w > SIZE or y + h > SIZE:
        raise ValueError(f"ROI must fit the {SIZE}x{SIZE} image and be at least 48x48")
    reference = Reference(preprocess(rgb), {name: float(available[name]) for name in required}, tuple(roi),
                          tuple(cube_seed) if cube_seed is not None else None, source_path=source_path)
    if reference.is_cube:
        reference.matcher()  # Reject an invalid reference before opening the ROS connection.
    return reference


def add_reference_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", type=Path, nargs="+",
                        help="First-frame recordings; multiple paths are supported with --cube-color")
    source.add_argument("--training-hdf5", type=Path,
                        help="CubeInCup training HDF5 with head RGB and original WBC recording paths")
    parser.add_argument("--reference-joints", type=Path,
                        help="Recorded head and torso joint positions for a standalone RGB reference")
    parser.add_argument("--trusted-wbc", action="store_true")
    parser.add_argument("--wbc-color", choices=("bgr", "rgb"), default="bgr")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cube-seed", nargs=2, type=int, metavar=("X", "Y"),
                      help="Cube face pixel in the 224x224 reference")
    mode.add_argument("--cube-color", choices=tuple(CUBE_COLORS), help="Track a lab cube anywhere in the head image")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))


def load_cli_reference(args, parser):
    if args.training_hdf5 is not None and (args.cube_color is None or not args.trusted_wbc):
        parser.error("--training-hdf5 requires --cube-color and --trusted-wbc for the original lab recordings")
    if args.cube_color is not None:
        if args.roi is not None or (args.reference_joints is not None
                                    and (args.reference is None or len(args.reference) != 1)):
            parser.error("--cube-color uses the full frame; --reference-joints applies to one image")
        detector = CubeColorDetector(args.cube_color)
        if args.training_hdf5 is not None:
            return choose_cube_reference(training_references(args.training_hdf5, args.wbc_color == "bgr"), detector)
        return select_cube_reference(args.reference, detector, args.trusted_wbc,
                                     args.wbc_color == "bgr", args.reference_joints)
    if args.roi is None or len(args.reference) != 1:
        parser.error("Provide one reference and --roi, or use --cube-color for automatic detection")
    return load_reference(args.reference[0], args.roi, args.trusted_wbc, args.wbc_color == "bgr",
                          args.reference_joints, cube_seed=args.cube_seed)


def select_cube_reference(paths, detector, trusted_wbc=False, wbc_bgr=True, image_joints=None):
    """Choose one actual demo near the center of the unambiguous training detections."""
    references = (load_reference(path, (0, 0, SIZE, SIZE), trusted_wbc, wbc_bgr, image_joints) for path in paths)
    return choose_cube_reference(references, detector)


def training_references(dataset, wbc_bgr):
    """Read up to eight training first frames with posture from their matching WBC rows."""
    import h5py

    with h5py.File(dataset, "r") as stream:
        names = stream["mask/train"][:].astype(str)
        if not len(names):
            raise ValueError("The training split is empty")
        for index in np.linspace(0, len(names) - 1, num=min(8, len(names)), dtype=int):
            name = names[index]
            episode = stream["data"][name]
            recording_dir = Path(episode.attrs["source_recording"])
            recordings = list(recording_dir.glob("*.npz"))
            if len(recordings) != 1:
                raise ValueError(f"{name}: expected the original WBC NPZ in {recording_dir}")
            row = int(episode.attrs.get("source_row_start", 0))
            if row < 0:
                raise ValueError(f"{name}: invalid source row {row}")
            rgb, joints, positions = load_npz_reference(recordings[0], True, wbc_bgr, row=row)
            saved = episode["obs/head_rgb"][0]
            if not np.array_equal(rgb, saved):
                raise ValueError(f"{name}: recorded head frame does not match the first HDF5 image")
            yield reference_from_frame(saved, joints, positions, (0, 0, SIZE, SIZE),
                                       f"{dataset}::{name}[0]")


def choose_cube_reference(references, detector):
    accepted = []
    count = 0
    for reference in references:
        count += 1
        candidates = detector(reference.rgb)
        if len(candidates) == 1:
            reference.detector = detector
            reference.cube_target = candidates[0]
            accepted.append(reference)
    if not accepted:
        raise ValueError(f"No unique cube found in any of {count} training first frames")
    centers = np.asarray([ref.cube_target["center_xy_px"] for ref in accepted])
    index = np.argmin(np.linalg.norm(centers - np.median(centers, axis=0), axis=1))
    return accepted[index]


def load_npz_reference(path, trusted_wbc, wbc_bgr, *, row=0):
    with np.load(path, allow_pickle=False) as data:
        if {"trajectory_metadata", "arr_0"} <= set(data.files):
            if not trusted_wbc:
                raise ValueError("Use --trusted-wbc for a trusted local WBC recording")
            with ZipFile(path) as archive:
                obs = read_wbc_array(archive, "arr_0")[row]["obs"]
                names = read_wbc_array(archive, "trajectory_metadata").item()["joint_names"]
            positions = obs["joint_pos"]
            with np.load(path.parent / obs["head_rgb"], allow_pickle=False) as head:
                rgb = head["frame"]
            if wbc_bgr:
                rgb = rgb[..., ::-1]
        else:
            rgb, names, positions = data["rgb"], data["joint_names"], data["joint_pos"]
    return rgb, names, positions


class WbcArrayUnpickler(pickle.Unpickler):
    """Allow NumPy arrays written by either NumPy 1 or 2."""

    def find_class(self, module, name):
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("_reconstruct", "scalar"):
            return getattr(np.core.multiarray, name)
        raise pickle.UnpicklingError(f"Unexpected WBC recording object: {module}.{name}")


def read_wbc_array(archive, key):
    with archive.open(key + ".npy") as entry:
        stream = BytesIO(entry.read())
    version = np.lib.format.read_magic(stream)
    if version not in ((1, 0), (2, 0)):
        raise ValueError(f"Unsupported WBC NPY version: {version}")
    read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                   else np.lib.format.read_array_header_2_0)
    shape, _, dtype = read_header(stream)
    value = WbcArrayUnpickler(stream).load()
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
        raise ValueError(f"Inconsistent WBC array: {key}")
    return value


def read_calibration(path, reference, camera):
    data = json.loads(path.read_text())
    if (data.get("source") != "supervised_hardware_probes"
            or data.get("reference_key") != reference.key or data.get("camera") != camera):
        raise ValueError("Calibration does not match the reference, ROI, posture and camera")
    count, residual = data.get("probe_count"), data.get("fit_rmse_px")
    if (type(count) is not int or count < 4 or type(residual) not in (int, float)
            or not 0 <= residual <= MAX_PROBE_RMSE_PX):
        raise ValueError("Missing or invalid supervised calibration fit statistics")
    jacobian = np.asarray(data["jacobian_px_per_m_rad"], dtype=float)
    validate_jacobian(jacobian, reference.flow_size)
    return jacobian


def validate_jacobian(jacobian, flow_size=10):
    if jacobian.shape != (flow_size, 2) or not np.isfinite(jacobian).all():
        raise ValueError("Invalid image Jacobian")
    singular = np.linalg.svd(jacobian * HARD_LIMITS, compute_uv=False)
    if singular[-1] < .3 or singular[0] / singular[-1] > 30.:
        raise ValueError("Measured image Jacobian is poorly conditioned")


def confident(alignment, reference):
    if reference.is_cube:
        return alignment.status == "ok"
    confidence = alignment.confidence
    return (alignment.status == "ok" and confidence["inliers"] >= 12
            and confidence["inlier_ratio"] >= .5 and confidence["inlier_coverage"] >= .08
            and confidence["overlap"] >= .75 and alignment.residual <= .10)


def calibrate(reference, camera, sample_path):
    """Fit pixel change against externally measured, supervised forward/yaw probes."""
    align = reference.matcher()
    movements, flows = [], []
    for sample in json.loads(sample_path.read_text()):
        increment = np.asarray([sample["forward_m"], sample["yaw_rad"]], dtype=float)
        if not np.isfinite(increment).all() or np.any(np.abs(increment) > HARD_LIMITS):
            raise ValueError("A calibration probe exceeded the supervised measurement bounds")
        aligned = []
        for field in ("before", "after"):
            image = cv2.imread(str(sample_path.parent / sample[field]))
            if image is None:
                raise ValueError(f"Cannot read calibration image {sample[field]}")
            estimate = align(preprocess(image[..., ::-1]))
            if not confident(estimate, reference):
                raise ValueError(f"Low confidence on calibration image {sample[field]}: {estimate.status}")
            aligned.append(estimate.flow)
        movements.append(increment)
        flows.append(aligned[1] - aligned[0])
    if len(movements) < 4:
        raise ValueError("Collect at least four probes covering both signs of both axes")
    moves = np.stack(movements)
    if not (np.all(moves.min(axis=0) < 0) and np.all(moves.max(axis=0) > 0)):
        raise ValueError("Collect probes covering both signs of both axes")
    fit, _, rank, _ = np.linalg.lstsq(moves, flows, rcond=None)
    if rank != 2 or np.linalg.cond(moves / HARD_LIMITS) > 30.:
        raise ValueError("Collect independent forward and yaw probes")
    residual = float(np.sqrt(np.mean((moves @ fit - flows) ** 2)))
    if residual > MAX_PROBE_RMSE_PX:
        raise ValueError("Supervised measurements do not fit one local image Jacobian")
    validate_jacobian(fit.T, reference.flow_size)
    return dict(source="supervised_hardware_probes", reference_key=reference.key, camera=camera,
                jacobian_px_per_m_rad=fit.T.tolist(), probe_count=len(moves), fit_rmse_px=residual)


class StopRefinement(Exception):
    """A safe termination with a reason suitable for diagnostics."""


def preview_plan(jacobian, flow, limits, steps):
    """Project a few bounded commands from a single image using the local linear model."""
    plan = []
    for step in range(steps):
        delta, _ = bounded_correction(jacobian, flow, limits)
        if not np.any(delta):
            break
        flow = flow + jacobian @ delta
        error = float(np.sqrt(np.mean(np.sum(flow.reshape(-1, 2) ** 2, axis=1))))
        plan.append(dict(step=step + 1, forward_cm=float(100 * delta[0]),
                         yaw_deg=float(np.rad2deg(delta[1])), predicted_image_error_px=error))
        if error <= 1.5:
            break
    return dict(model="local linear prediction from one image", clearance="unchecked",
                executed=False, steps=plan)


def refine(navigation_succeeded, hardware, reference, jacobian, output, *,
           motion=None, steps=3, translation_m=.01, timeout=12., clock=monotonic, manual_start=False,
           cancel_requested=None, observe=None):
    """Run at a manually positioned base or after successful navigation."""
    if not (1 <= steps <= 3 and 0 < translation_m <= HARD_LIMITS[0]
            and np.isfinite(timeout) and 0 < timeout <= 30.):
        raise ValueError("Invalid refinement bounds")
    if jacobian is not None:
        validate_jacobian(jacobian, reference.flow_size)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(mode="active" if motion is not None else "dry_run", iterations=[],
                  tracking="cube_centroid" if reference.is_cube else "scene_ransac",
                  reference_path=reference.source_path, reference_joints_rad=reference.joints,
                  start="manual" if manual_start else "nav2")
    deadline = clock() + timeout
    frames = []
    awaiting_frame = False
    motion_acquired = False

    def check_time():
        if cancel_requested is not None and cancel_requested():
            raise StopRefinement("cancelled")
        if clock() >= deadline:
            raise TimeoutError("Refinement deadline")

    def ready(after):
        hardware.wait_stopped(after, deadline)
        check_time()
        hardware.verify_posture(reference.joints, after, deadline)
        check_time()

    try:
        check_time()
        if not (navigation_succeeded or manual_start):
            raise StopRefinement("navigation_failed")
        if motion is not None and jacobian is None:
            raise StopRefinement("hardware_calibration_required")
        align = reference.matcher()
        if motion is not None:
            if motion.acquire(deadline) is not True:
                raise StopRefinement("guard_unavailable")
            motion_acquired = True
            motion.stop(deadline)
            hardware.wait_stopped(clock(), deadline)
            check_time()
            # The guarded backend must approve the head sweep and call the existing head action.
            if not manual_start:
                motion.prepare_head({name: reference.joints[name] for name in HEAD}, deadline)
        after = clock()
        ready(after)
        after = clock()
        best = np.inf
        expected_cube_flow = None
        for iteration in range(steps + 1):
            check_time()
            rgb, stamp = hardware.head_rgb(after, deadline)
            if not np.isfinite(stamp) or not after < stamp <= clock() or clock() - stamp > .35:
                raise StopRefinement("stale_image")
            image = preprocess(rgb)
            frames.append(image)
            awaiting_frame = False
            alignment = align(image)
            row = dict(iteration=iteration, frame_monotonic=stamp,
                       odometry=hardware.odometry(), **alignment.metrics())
            result["iterations"].append(row)
            if observe is not None:
                observe(row)
            check_time()
            if clock() - stamp > .35:
                raise StopRefinement("stale_image")
            hardware.check_stationary_posture(reference.joints)
            if not confident(alignment, reference):
                raise StopRefinement("low_visual_confidence")
            # A different same-color blob can become the only candidate after a move.
            if expected_cube_flow is not None and np.linalg.norm(alignment.flow - expected_cube_flow) > 4.:
                raise StopRefinement("cube_motion_inconsistent")
            error = alignment.error_px
            if error <= 1.5:
                raise StopRefinement("image_converged")
            if error > max(1.5 * best, best + 4.):
                raise StopRefinement("diverged")
            best = min(error, best)
            if iteration == steps:
                raise StopRefinement("iteration_limit")
            if jacobian is None:
                raise StopRefinement("hardware_calibration_required")
            limits = np.array([translation_m, HARD_LIMITS[1]])
            delta, _ = bounded_correction(jacobian, alignment.flow, limits)
            if not np.isfinite(delta).all() or np.any(np.abs(delta) > limits + 1e-12):
                raise StopRefinement("invalid_correction")
            row["proposed_forward_m_yaw_rad"] = delta.tolist()
            if motion is None:
                if manual_start:
                    result["motion_preview"] = preview_plan(jacobian, alignment.flow, limits, steps)
                raise StopRefinement("dry_run_proposal")
            # Verify image freshness again before the guarded backend can accept the command.
            check_time()
            if clock() - stamp > .35:
                raise StopRefinement("stale_image")
            if motion.clearance(float(delta[0]), float(delta[1]), deadline) is not True:
                raise StopRefinement("unsafe_movement")
            check_time()
            hardware.check_stationary_posture(reference.joints)
            if clock() - stamp > .35:
                raise StopRefinement("stale_image")
            # The backend owns continuous clearance, exclusive arbitration, physical
            # bounds and an independent watchdog. There is deliberately no raw Twist fallback.
            row["dispatched_forward_m_yaw_rad"] = delta.tolist()
            awaiting_frame = True
            try:
                actual = np.asarray(motion.execute_checked(float(delta[0]), float(delta[1]), deadline),
                                    dtype=float)
            except Exception as error:
                # The command may have reached the robot even if the reply was lost.
                result["motion_error"] = type(error).__name__
                raise StopRefinement("motion_unverified") from error
            if actual.shape != (2,) or not np.isfinite(actual).all():
                raise StopRefinement("motion_unverified")
            row["executed_forward_m_yaw_rad"] = actual.tolist()
            if np.any(np.abs(actual) > limits) or np.any(actual * delta < -1e-12):
                raise StopRefinement("motion_out_of_bounds")
            if not np.any(actual):
                raise StopRefinement("no_measured_motion")
            if reference.is_cube:
                expected_cube_flow = alignment.flow + jacobian @ actual
            check_time()
            motion.stop(deadline)
            after = clock()
            ready(after)
            after = clock()
    except StopRefinement as reason:
        result["stop_reason"] = str(reason)
    except TimeoutError:
        result["stop_reason"] = "timeout"
    except Exception as error:
        result.update(stop_reason="hardware_or_input_error", detail=type(error).__name__)
    finally:
        if motion_acquired:
            try:
                # Emergency stop gets its own bounded budget even after the trial deadline.
                stop_deadline = clock() + 1.
                motion.stop(stop_deadline)
                hardware.wait_stopped(clock(), stop_deadline)
                motion.release(stop_deadline)
            except Exception as error:
                result.update(prior_stop_reason=result.get("stop_reason"), stop_reason="stop_unverified",
                              stop_detail=type(error).__name__)
        result["final_rgb_available"] = bool(frames) and not awaiting_frame
        try:
            save_diagnostics(output, reference.rgb, frames, result["final_rgb_available"])
            if reference.is_cube and frames and result["iterations"]:
                save_cube_overlay(output, reference.rgb, frames[0], result["iterations"][0]["confidence"])
        except (OSError, cv2.error) as error:
            result.update(final_rgb_available=False, diagnostics_error=type(error).__name__)
            if result.get("stop_reason") not in MOTION_FAULTS:
                result.update(prior_stop_reason=result.get("stop_reason"), stop_reason="diagnostics_error")
        statuses = {"image_converged": "converged", "dry_run_proposal": "proposed"}
        result["status"] = statuses.get(result.get("stop_reason"), "stopped")
        staged = output / ".refinement.json.tmp"
        try:
            staged.write_text(json.dumps(result, indent=2))
            staged.replace(output / "refinement.json")
        finally:
            staged.unlink(missing_ok=True)
    return result


def save_diagnostics(output, reference, frames, final_available):
    def save(name, rgb):
        if not cv2.imwrite(str(output / f"{name}.png"), rgb[..., ::-1]):
            raise OSError(f"Could not save {name}.png")

    save("reference_rgb", reference)
    if frames:
        save("initial_rgb", frames[0])
    if final_available:
        save("final_rgb", frames[-1])
        save("reference_initial_final", np.hstack([reference, frames[0], frames[-1]]))


def save_cube_overlay(output, reference, current, confidence):
    images = []
    for rgb, boxes in ((reference, [confidence["cube_reference"]]), (current, confidence["cube_candidates"])):
        drawing = rgb[..., ::-1].copy()
        for box in boxes:
            x, y, width, height = map(round, box["bbox_xywh"])
            center = tuple(round(value) for value in box["center_xy_px"])
            cv2.rectangle(drawing, (x, y), (x + width - 1, y + height - 1), (255, 0, 255), 1)
            cv2.circle(drawing, center, 2, (0, 255, 255), -1)
        images.append(drawing)
    if not cv2.imwrite(str(output / "cube_reference_and_live.png"), np.hstack(images)):
        raise OSError("Could not save cube tracking overlay")
