"""Run an RGB-only final-pose correction experiment in RoboCasa."""

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
import json
from time import monotonic

import cv2
import imageio.v2 as imageio
import numpy as np

from rby1_mobipi.experiments.image_registration import METHODS, Registration, bounded_correction
from rby1_mobipi.paths import REPOSITORY_ROOT, experiment_root


HEAD_CAMERA = "robot0_head_camera"
HEAD_TILT_DEG = 50.
SCENE_CAMERA = "robot0_agentview_right"
COUNTER = "counter_2_main_group"
# World x/y (m) and yaw (rad) from the verified 50° axial benchmark.
REFERENCE_POSE = (3.9246571259476477, -1.1880722111852677, 1.5700759887695312)
IMAGE_SIZE = 480
ROI = (190, 0, 254, 214)  # Outlet, backsplash and the clear section of countertop.
PULSE_SPEED = np.array([.10, .12])  # m/s and rad/s
PROBE_TICKS = np.array([5, 6])
MAX_PULSE_TICKS = 8
POSITION_THRESHOLD_M = .02
YAW_THRESHOLD_DEG = 2.
IMAGE_THRESHOLD_PX = 1.5
OFFSET_CONVENTION = "Positive longitudinal offsets start farther from the counter; negative offsets start closer."
ROBUSTNESS_CASES = (
    (10., 5.), (10., -5.), (20., 5.), (20., -5.), (30., 10.), (30., -10.),
    (-10., 0.), (-20., 5.), (-20., -5.),
)


def make_environment():
    import robocasa  # Registers RoboCasa environments.
    import robosuite
    from robosuite.controllers import load_composite_controller_config

    controller = (
        REPOSITORY_ROOT / "assets/robosuite/controllers/config/robots/default_rby1_whole_body_ik.json"
    )
    return robosuite.make(
        "Kitchen", robots="RBY1", base_types="RBY1MobileBase",
        controller_configs=load_composite_controller_config(str(controller), robot="RBY1"),
        layout_and_style_ids=[[1, 1]], init_robot_base_pos=COUNTER, seed=7,
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
        ignore_done=True, hard_reset=False,
    )


class Simulator:
    def __init__(self, env, *, reference_pose=None, native_image_size=IMAGE_SIZE, clearance=None):
        from rby1_mobipi.robot import navigation

        self.env = env
        self.nav = navigation
        if reference_pose is None:
            self.env.reset()
            self.nav.set_task_pose(env, "VisualServoing", head_pose=(0, np.deg2rad(HEAD_TILT_DEG)))
            reference_pose = REFERENCE_POSE
        self.native_image_size = native_image_size
        self.clearance = clearance
        self.joints = self.nav.get_robot_joint_qpos(env)
        self.initial_state = env.sim.get_state()
        self.reference_pose = np.array(reference_pose)
        yaw = self.reference_pose[2]
        self.forward = np.array([np.cos(yaw), np.sin(yaw)])
        self.driver = self.nav._BaseDriver(env, None, self.joints, lambda: None)
        self.increment_per_tick = PULSE_SPEED / env.control_freq
        self.max_increment = self.increment_per_tick * MAX_PULSE_TICKS

    def place(self, offset_m=0., yaw_deg=0.):
        """Restore the scene and place the base; positive offsets move away from the counter."""
        self.env.sim.set_state(self.initial_state)
        pose = self.reference_pose.copy()
        pose[:2] -= offset_m * self.forward
        pose[2] += np.deg2rad(yaw_deg)
        self.nav.set_base_vec(self.env.sim, pose)
        self.nav.set_robot_joint_qpos(self.env, self.joints)
        self.env.sim.forward()
        return self.contacts()

    def pose(self):
        return self.nav.get_base_vec(self.env.sim)

    def contacts(self):
        return self.nav.robot_env_contacts(self.env.sim)

    def motion_status(self):
        if self.contacts():
            return "contact"
        if self.clearance is not None and not self.clearance():
            return "clearance_limit"
        return "ok"

    def capture(self, camera=HEAD_CAMERA):
        size = self.native_image_size if camera == HEAD_CAMERA else IMAGE_SIZE
        image = self.nav.render_cameras(self.env.sim, [camera], size)[0]
        if size != IMAGE_SIZE:
            image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        return image

    def pulse(self, ticks, record=None, deadline=np.inf, observe=None):
        """Apply bounded forward/yaw velocities for the requested control ticks."""
        ticks = np.clip(ticks, -MAX_PULSE_TICKS, MAX_PULSE_TICKS)
        status = "ok"
        for tick in range(int(np.max(np.abs(ticks))) + 4):
            if (safety := self.motion_status()) != "ok":
                return safety
            if monotonic() >= deadline:
                status = "timeout"
                break
            velocity = np.where(tick < np.abs(ticks), np.sign(ticks) * PULSE_SPEED, 0.)
            self.driver.step(*velocity)
            if observe is not None:
                observe()
            if record is not None and tick % 2 == 1:
                record()
        if status == "timeout":
            self.driver.step(0., 0.)
            if observe is not None:
                observe()
        safety = self.motion_status()
        return status if safety == "ok" else safety


def calibrate(sim, registration, methods):
    """Measure the local image Jacobian in forward-metres / yaw-radians of command."""
    columns = {method: [] for method in methods}
    diagnostics = {method: [] for method in methods}
    for axis, duration in enumerate(PROBE_TICKS):
        samples = []
        for sign in (-1, 1):
            if sim.place():
                raise RuntimeError("Reference pose has robot-fixture contact")
            ticks = np.zeros(2, dtype=int)
            ticks[axis] = sign * duration
            if (status := sim.pulse(ticks)) != "ok":
                raise RuntimeError(f"Jacobian probe failed: {status}")
            image = sim.capture()
            samples.append({method: registration.align(image, method) for method in methods})
        for method in methods:
            negative, positive = (sample[method] for sample in samples)
            diagnostics[method].append([negative.metrics(), positive.metrics()])
            if negative.flow is not None and positive.flow is not None:
                extent = 2 * duration * sim.increment_per_tick[axis]
                columns[method].append((positive.flow - negative.flow) / extent)

    jacobians = {}
    for method, vectors in columns.items():
        if len(vectors) == 2:
            jacobian = np.column_stack(vectors)
            # Check observability in comparable units of one maximum forward/yaw command.
            singular = np.linalg.svd(jacobian * sim.max_increment, compute_uv=False)
            if singular[-1] >= 1.0 and singular[0] / singular[-1] <= 30.:
                jacobians[method] = jacobian
    return jacobians, diagnostics


def save_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")


def video_frame(sim, reference, current, label, iteration):
    panels = [sim.capture(SCENE_CAMERA), current, reference]
    frame = np.hstack(panels).copy()
    for i, caption in enumerate((f"{label} | iteration {iteration}", "Current head RGB",
                                 "Reference head RGB")):
        x = i * IMAGE_SIZE + 12
        cv2.rectangle(frame, (x - 4, 8), (x + 395, 36), (30, 30, 30), -1)
        cv2.putText(frame, caption, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, .54,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def run_trial(sim, registration, reference, jacobian, method, offset, yaw, args, folder,
              *, start_from_current=False, save_video=True):
    folder.mkdir()
    if not start_from_current:
        sim.place(offset / 100, yaw)
    motion_status = sim.motion_status()
    if motion_status == "contact":
        motion_status = "initial_contact"
    image = sim.capture()
    initial_image = image
    alignment = registration.align(image, method)
    initial_alignment = alignment
    history = []
    best_error = np.inf
    stall = 0
    start = monotonic()
    sim_start = sim.env.sim.data.time
    label = (f"{method} | After navigation" if start_from_current
             else f"{method} | {offset:+g} cm / {yaw:+g} deg")
    status = "iteration_limit"
    previous_axle = sim.driver.pose()
    forward_m = backward_m = 0.

    def measure_travel():
        # Evaluation only. Project axle displacement onto the midpoint body heading;
        # measuring at the axle keeps turns in place out of the translation metric.
        nonlocal previous_axle, forward_m, backward_m
        axle = sim.driver.pose()
        heading = previous_axle[2] + .5 * sim.nav.angle_wrap(axle[2] - previous_axle[2])
        distance = float((axle[:2] - previous_axle[:2]) @ [np.cos(heading), np.sin(heading)])
        forward_m += max(distance, 0.)
        backward_m += max(-distance, 0.)
        previous_axle = axle

    writer = (imageio.get_writer(folder / "correction.mp4", fps=10, codec="libx264",
                                 macro_block_size=16, ffmpeg_log_level="error")
              if save_video else nullcontext())
    with writer as video:

        def record(current=None):
            if current is None:
                current = sim.capture()
            video.append_data(video_frame(sim, reference, current, label, iteration))

        for iteration in range(args.max_iterations + 1):
            if save_video and iteration == 0:
                record(image)
                record(image)
            # Ground truth is logged for evaluation. All decisions below use image
            # measurements, contact, elapsed time or the command budget.
            delta = sim.pose() - sim.reference_pose
            position_error = float(np.linalg.norm(delta[:2]))
            yaw_error = float(np.rad2deg(sim.nav.angle_wrap(delta[2])))
            error = alignment.error_px
            row = dict(iteration=iteration, position_error_m=position_error, yaw_error_deg=yaw_error,
                       forward_travel_cm=100 * forward_m, backward_travel_cm=100 * backward_m,
                       wall_time_s=monotonic() - start,
                       sim_time_s=sim.env.sim.data.time - sim_start, **alignment.metrics())
            history.append(row)
            if motion_status != "ok":
                status = motion_status
                break
            if error is None:
                status = "insufficient_visual_confidence"
                break
            if row["wall_time_s"] >= args.timeout:
                status = "timeout"
                break
            if error <= IMAGE_THRESHOLD_PX:
                status = "converged"
                break
            if jacobian is None:
                status = "jacobian_unavailable"
                break
            if error > max(1.5 * best_error, best_error + 4.):
                status = "diverged"
                break
            if error < best_error - .15:
                best_error, stall = error, 0
            else:
                stall += 1
                if stall >= 4:
                    status = "stalled"
                    break
            if iteration == args.max_iterations:
                break
            # Least squares over five ROI points, scaled as a unit to keep the direction.
            increment, scale = bounded_correction(jacobian, alignment.flow, sim.max_increment)
            ticks = np.rint(increment / sim.increment_per_tick).astype(int)
            if not np.any(ticks):
                status = "command_resolution"
                break
            row["command_forward_m_yaw_rad"] = (ticks * sim.increment_per_tick).tolist()
            row["command_forward_yaw_ticks"] = ticks.tolist()
            row["correction_scale_divisor"] = scale
            motion_status = sim.pulse(ticks, record=record if save_video else None,
                                      deadline=start + args.timeout,
                                      observe=measure_travel)
            image = sim.capture()
            alignment = registration.align(image, method, previous=alignment.warp)

        if save_video:
            for _ in range(5):
                record(image)

    save_rgb(folder / "initial_rgb.png", initial_image)
    save_rgb(folder / "final_rgb.png", image)
    save_rgb(folder / "initial_overlay.png", registration.overlay(initial_image, initial_alignment))
    save_rgb(folder / "final_overlay.png", registration.overlay(image, alignment))
    first, last = history[0], history[-1]
    within_pose_threshold = (last["position_error_m"] <= POSITION_THRESHOLD_M
                             and abs(last["yaw_error_deg"]) <= YAW_THRESHOLD_DEG)
    safe = status not in ("initial_contact", "contact", "clearance_limit")
    success = safe and within_pose_threshold
    outcome_reason = status
    if status == "converged" and not success:
        outcome_reason = "pose_threshold_missed"
    trial = dict(
        method=method, offset_cm=offset, initial_yaw_offset_deg=yaw, status=status,
        success=success, outcome_reason=outcome_reason, iterations=last["iteration"],
        initial_position_error_cm=100 * first["position_error_m"],
        final_position_error_cm=100 * last["position_error_m"],
        initial_position_error_m=first["position_error_m"],
        final_position_error_m=last["position_error_m"],
        initial_yaw_error_deg=first["yaw_error_deg"], final_yaw_error_deg=last["yaw_error_deg"],
        initial_image_error_px=first["image_error_px"], final_image_error_px=last["image_error_px"],
        forward_travel_cm=last["forward_travel_cm"], backward_travel_cm=last["backward_travel_cm"],
        limited_corrections=sum(entry.get("correction_scale_divisor", 1.) > 1. for entry in history),
        sim_time_s=last["sim_time_s"], wall_time_s=last["wall_time_s"],
        convergence_sim_s=last["sim_time_s"] if status == "converged" else None,
        convergence_wall_s=last["wall_time_s"] if status == "converged" else None,
        registration=last["registration"], folder=folder.name,
    )
    (folder / "metrics.json").write_text(json.dumps(
        dict(summary=trial, iterations=history, final_contacts=sim.contacts()), indent=2))
    print(f"{folder.name}: {status}, {last['registration']}, "
          f"{100 * last['position_error_m']:.2f} cm, {last['yaw_error_deg']:.2f} deg, "
          f"{last['iteration']} iterations", flush=True)
    return trial, history


def save_summary(output, trials, histories, methods):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    summary = {}
    figure, axes = plt.subplots(len(methods), 3, squeeze=False, figsize=(15, 3.5 * len(methods)))
    for row, method in enumerate(methods):
        failures = []
        visual_stops = []
        for trial, history in zip(trials, histories):
            if trial["method"] != method:
                continue
            label = f"{trial['offset_cm']:+g} cm, {trial['initial_yaw_offset_deg']:+g}°"
            iterations = [entry["iteration"] for entry in history]
            axes[row, 0].plot(iterations, [100 * entry["position_error_m"] for entry in history],
                              marker=".", label=label)
            axes[row, 1].plot(iterations, [abs(entry["yaw_error_deg"]) for entry in history],
                              marker=".", label=label)
            errors = np.array([entry["image_error_px"] for entry in history], dtype=float)
            axes[row, 2].plot(iterations, errors, marker=".", label=label)
            failures.append(not trial["success"])
            visual_stops.append(trial["status"] == "converged")
        summary[method] = dict(trials=len(failures), failures=sum(failures),
                               failure_rate=sum(failures) / len(failures),
                               visually_converged=sum(visual_stops))
        for axis, ylabel, limit in zip(
                axes[row], ("Position error (cm)", "Absolute yaw error (deg)", "Image error (px RMS)"),
                (100 * POSITION_THRESHOLD_M, YAW_THRESHOLD_DEG, IMAGE_THRESHOLD_PX)):
            axis.axhline(limit, color="gray", linestyle="--", linewidth=1)
            axis.set(title=method.upper(), xlabel="Correction iteration", ylabel=ylabel)
        axes[row, 0].legend(fontsize="small", ncols=2)
    figure.tight_layout()
    figure.savefig(output / "convergence.png", dpi=150)
    plt.close(figure)
    (output / "summary.json").write_text(json.dumps(dict(methods=summary, trials=trials), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=OFFSET_CONVENTION)
    parser.add_argument("--suite", choices=("axial", "robustness"), default="axial",
                        help="Use the original axial sweep or the nine paired robustness cases")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--offsets-cm", nargs="+", type=float)
    parser.add_argument("--yaw-offsets-deg", nargs="+", type=float)
    parser.add_argument("--max-iterations", type=int, default=18)
    parser.add_argument("--timeout", type=float, default=90., help="Per-trial wall-clock seconds")
    args = parser.parse_args()
    if args.suite == "robustness" and (args.offsets_cm is not None or args.yaw_offsets_deg is not None):
        parser.error("The robustness suite uses fixed offset pairs. Use the axial suite for a custom grid.")
    offsets = args.offsets_cm or [5., 10., 20., 30.]
    yaws = args.yaw_offsets_deg or [0.]
    if (len(set(args.methods)) != len(args.methods)
            or len(set(offsets)) != len(offsets) or len(set(yaws)) != len(yaws)
            or any(not -20 <= x <= 30 for x in offsets)
            or any(not -10 <= x <= 10 for x in yaws)
            or not np.isfinite(args.timeout) or args.timeout <= 0 or args.max_iterations < 1):
        parser.error("Use unique methods and offsets, offsets in [-20, 30] cm, yaw in [-10, 10] degrees, "
                     "and positive iteration and time limits")
    cases = ROBUSTNESS_CASES if args.suite == "robustness" else [
        (offset, yaw) for yaw in yaws for offset in offsets
    ]
    cv2.setNumThreads(1)
    env = make_environment()
    try:
        sim = Simulator(env)
        if sim.place():
            raise RuntimeError("Reference pose has robot-fixture contact")
        output = experiment_root() / "VisualServoing" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        output.mkdir(parents=True)
        print(output, flush=True)
        reference = sim.capture()
        save_rgb(output / "reference_rgb.png", reference)
        registration = Registration(reference, ROI)
        jacobians, diagnostics = calibrate(sim, registration, args.methods)
        calibration = dict(
            layout=1, style=1, seed=7, counter=COUNTER, roi_xywh=ROI, head_tilt_deg=HEAD_TILT_DEG,
            model="RBY1 (rby1a_1.2.xml)", base="RBY1MobileBase", reference_pose=sim.reference_pose.tolist(),
            probe_forward_m_yaw_rad=(PROBE_TICKS * sim.increment_per_tick).tolist(),
            pulse_speed_m_s_yaw_rad_s=PULSE_SPEED.tolist(),
            max_command_forward_m_yaw_rad=sim.max_increment.tolist(),
            image_threshold_px=IMAGE_THRESHOLD_PX, position_threshold_m=POSITION_THRESHOLD_M,
            yaw_threshold_deg=YAW_THRESHOLD_DEG, settings=vars(args), registrations=diagnostics,
            cases_cm_deg=cases, longitudinal_offset_convention=OFFSET_CONVENTION,
            travel_measurement="Axle motion projected onto the midpoint body heading per control tick",
            jacobian_px_per_m_rad={key: value.tolist() for key, value in jacobians.items()},
        )
        (output / "calibration.json").write_text(json.dumps(calibration, indent=2))
        trials, histories = [], []
        for offset, yaw in cases:
            for method in args.methods:
                folder = output / f"{method}_{offset:g}cm_{yaw:+g}deg"
                trial, history = run_trial(sim, registration, reference, jacobians.get(method),
                                           method, offset, yaw, args, folder)
                trials.append(trial)
                histories.append(history)
        save_summary(output, trials, histories, args.methods)
    finally:
        env.close()


if __name__ == "__main__":
    main()
