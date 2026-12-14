"""Navigate to a recorded CloseSingleDoor start and refine it using head RGB."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np

from mobipi.utils.env_utils import get_env_map_and_default_robot_init_pose
from rby1_mobipi.experiments.image_registration import Registration
from rby1_mobipi.experiments.visual_servoing import (
    HEAD_CAMERA, IMAGE_SIZE, Simulator, calibrate, run_trial, save_rgb,
)
from rby1_mobipi.paths import experiment_root
from rby1_mobipi.pipeline.run import navigate_to_pose
from rby1_mobipi.robot import navigation as nav
from rby1_mobipi.robot.sim_utils import raw_data, raw_model

DEFAULT_DATASET = (
    "CloseSingleDoor/demos/CloseSingleDoor_115demos/demo_im128_head_wrist.hdf5"
)
# Oven fascia beneath the microwave. Exclude the open microwave door and its object.
ROI = (45, 312, 429, 168)
CLEARANCE_M = .015


def load_reference(path, demo):
    from robomimic.utils.file_utils import get_env_metadata_from_dataset

    metadata = get_env_metadata_from_dataset(path)
    kwargs = metadata["env_kwargs"]
    if metadata["env_name"] != "CloseSingleDoor" or kwargs["robots"] != "RBY1":
        raise ValueError("Expected a recorded RoboCasa RB-Y1 CloseSingleDoor demonstration")
    with h5py.File(path, "r") as dataset:
        group = dataset[f"data/{demo}"]
        obs = group["obs"]
        rgb = obs[f"{HEAD_CAMERA}_image"][0]
        if rgb.ndim != 3 or rgb.shape[0] != rgb.shape[1] or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected a square uint8 RGB head observation at timestep zero")
        pose = None
        if "robot0_base_pos" in obs and "robot0_base_quat" in obs:
            pos, quat = obs["robot0_base_pos"][0], obs["robot0_base_quat"][0]
            if np.all(np.isfinite(np.r_[pos, quat])) and np.isclose(np.linalg.norm(quat), 1.):
                pose = np.r_[pos[:2], nav.T.mat2euler(nav.T.quat2mat(quat))[2]]
        return kwargs, json.loads(group.attrs["ep_meta"]), group.attrs["model_file"], (
            group["states"][0]), rgb, pose


def restore_reference(env, episode, xml, state, observed_pose):
    from robosuite.utils.binding_utils import MjSim

    env.set_ep_meta(episode)
    env.reset()
    source = MjSim.from_xml_string(env.edit_model_xml(xml))
    source.set_state_from_flattened(state)
    source.forward()
    x, y = source.data.get_body_xpos(nav.ROOT_BODY)[:2]
    yaw = nav.T.mat2euler(source.data.get_body_xmat(nav.ROOT_BODY))[2]
    xml_pose = np.array([x, y, yaw])
    if observed_pose is not None and np.allclose(observed_pose, xml_pose, atol=1e-4):
        pose, origin = observed_pose, "recorded_base_observation_verified_against_xml"
    else:
        pose, origin = nav.get_base_vec(env.sim), "configured_simulation_reference_placement"
    mobile = env.sim
    mobile_names = set(mobile.model.joint_names)
    missing = set(source.model.joint_names) - mobile_names
    if missing:
        raise ValueError(f"Mobile scene is missing recorded joints: {sorted(missing)}")
    for joint in source.model.joint_names:
        mobile.data.set_joint_qpos(joint, source.data.get_joint_qpos(joint))
        mobile.data.set_joint_qvel(joint, np.zeros_like(source.data.get_joint_qvel(joint)))
    nav.set_base_vec(mobile, pose)
    head = [float(source.data.get_joint_qpos(joint)) for joint in nav.HEAD_JOINTS]
    direction = -source.data.get_camera_xmat(HEAD_CAMERA)[:, 2]
    return pose, dict(
        pose_source=origin, observed_pose=None if observed_pose is None else observed_pose.tolist(),
        recorded_xml_body_pose=xml_pose.tolist(), reference_pose=pose.tolist(),
        head_pan_tilt_deg=np.rad2deg(head).tolist(),
        head_joint_rad=head, optical_axis_down_deg=float(np.rad2deg(np.arcsin(-direction[2]))),
        mobile_camera_xyz_delta_m=(mobile.data.get_camera_xpos(HEAD_CAMERA)
                                   - source.data.get_camera_xpos(HEAD_CAMERA)).tolist(),
    )


class SceneClearance:
    """Check MuJoCo geometry clearance for planning and the final velocity pulses."""

    def __init__(self, env):
        self.sim = env.sim
        self.model = model = raw_model(self.sim)
        self.data = raw_data(self.sim)
        self.robot_size = env.robots[0].robot_model.base.horizontal_radius
        names = [self.sim.model.geom_id2name(i) or "" for i in range(model.ngeom)]
        robot = np.array([name.startswith(nav.ROBOT_GEOM_PREFIXES) for name in names])
        floor = np.array([name.startswith("floor") for name in names])
        collision_geom = (model.geom_contype | model.geom_conaffinity) != 0
        left, right = np.meshgrid(np.flatnonzero(robot & collision_geom),
                                  np.flatnonzero(~robot & ~floor & collision_geom))
        allowed = ((model.geom_contype[left] & model.geom_conaffinity[right])
                   | (model.geom_contype[right] & model.geom_conaffinity[left])) != 0
        self.left, self.right = left[allowed], right[allowed]
        self.radius = model.geom_rbound[self.left] + model.geom_rbound[self.right] + CLEARANCE_M

    def __call__(self):
        delta = self.data.geom_xpos[self.left] - self.data.geom_xpos[self.right]
        candidates = np.einsum("ij,ij->i", delta, delta) <= self.radius ** 2
        return all(mujoco.mj_geomDistance(self.model, self.data, i, j, CLEARANCE_M, None)
                   >= CLEARANCE_M for i, j in zip(self.left[candidates], self.right[candidates]))

    def compute_score(self, _images, _edited, poses, **_kwargs):
        # The planner queries hypothetical poses before issuing velocity commands.
        # Restore the live state before it executes any part of the path.
        saved = self.sim.get_state()
        free = []
        try:
            for pose in poses:
                nav.set_base_vec(self.sim, pose)
                free.append(not nav.robot_env_contacts(self.sim) and self())
        finally:
            self.sim.set_state(saved)
            self.sim.forward()
        return np.asarray(free, dtype=bool)


def run(args, output, summary=None, *, save_video=True):
    import robocasa  # Registers RoboCasa environments.
    import robosuite

    if summary is None:
        summary = {}
    summary.update(dataset=str(args.dataset.resolve()), demo=args.demo, frame=0,
                   stage="load_reference", navigation_attempted=False)
    kwargs, episode, xml, state, recorded, base = load_reference(args.dataset, args.demo)
    save_rgb(output / "recorded_reference_rgb.png", recorded)
    summary.update(stage="restore_reference", layout_id=episode["layout_id"],
                   style_id=episode["style_id"])
    kwargs.pop("layout_ids", None)
    kwargs.pop("style_ids", None)
    kwargs.update(base_types="RBY1MobileBase",
                  layout_and_style_ids=[[episode["layout_id"], episode["style_id"]]],
                  has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                  hard_reset=True, ignore_done=True)
    env = robosuite.make("CloseSingleDoor", **kwargs)
    try:
        pose, reference_info = restore_reference(env, episode, xml, state, base)
        clearance = SceneClearance(env)
        sim = Simulator(env, reference_pose=pose, native_image_size=recorded.shape[0],
                        clearance=clearance)
        summary.update(stage="reference_check", **reference_info)
        restored = sim.capture()
        reference = cv2.resize(recorded, (IMAGE_SIZE, IMAGE_SIZE))
        check = Registration(reference, ROI).align(restored, "ransac")
        compatible = check.status == "ok" and check.error_px <= 10. and check.residual <= .08
        summary.update(
            roi_xywh=ROI,
            clearance_m=CLEARANCE_M, recorded_image_compatible=compatible,
            recorded_vs_restored=check.metrics(),
            reference_kind="simulation_rendered_smoke" if args.rendered_reference_smoke else "recorded",
        )
        summary_path = output / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        save_rgb(output / "restored_reference_check.png", restored)
        if not compatible and not args.rendered_reference_smoke:
            summary["stage"] = "reference_incompatible"
            raise RuntimeError("Recorded RGB is incompatible with the mobile scene; see summary.json. "
                               "Use --rendered-reference-smoke only for a separate integration test.")
        if args.rendered_reference_smoke:
            reference = restored
            save_rgb(output / "smoke_reference_rgb.png", reference)
        registration = Registration(reference, ROI)
        summary["stage"] = "calibration"
        try:
            jacobians, diagnostics = calibrate(sim, registration, ("ransac",))
            summary["calibration"] = diagnostics["ransac"]
        except RuntimeError as error:
            # Still measure navigation if the scene and start pass their checks.
            jacobians = {}
            summary["calibration_error"] = str(error)
        _, floor, _, _, _ = get_env_map_and_default_robot_init_pose(env=env)
        summary["stage"] = "initial_clearance"
        if sim.place(.55) or not clearance():
            summary["initial_contacts"] = sim.contacts()
            raise RuntimeError("The nearby navigation start fails the clearance check")
        summary["navigation_start"] = sim.pose().tolist()
        summary.update(stage="navigation", navigation_attempted=True)
        nav_result = navigate_to_pose(env, pose, clearance, floor, None, "velocity")
        nav_result.pop("images")
        np.savez(output / "navigation.npz", poses=nav_result.pop("base_vec_history"),
                 waypoints=nav_result.pop("waypoints"))
        summary["navigation"] = nav_result
        position = float(np.linalg.norm(sim.pose()[:2] - pose[:2]))
        yaw = float(abs(nav.angle_wrap(sim.pose()[2] - pose[2])))
        # Match the existing pipeline's arrival gate.
        arrived = (position <= .05 and yaw <= .05 and not nav_result["stuck"]
                   and not nav_result["num_collision_steps"] and not nav_result["final_contacts"])
        summary.update(navigation_success=arrived, navigation_position_error_cm=100 * position,
                       navigation_yaw_error_deg=float(np.rad2deg(yaw)))
        summary_path.write_text(json.dumps(summary, indent=2, default=lambda x: x.tolist()))
        if not arrived:
            save_rgb(output / "navigation_failure_rgb.png", sim.capture())
            raise RuntimeError("Navigation did not pass the existing arrival gate")
        summary["stage"] = "refinement"
        nav.set_part_pose(env, "head", nav.HEAD_JOINTS, reference_info["head_joint_rad"])
        if not np.allclose(nav.get_robot_joint_qpos(env), sim.joints, atol=1e-5):
            # Settling can move torso/arms slightly. Restore the recorded posture for camera parity.
            nav.set_robot_joint_qpos(env, sim.joints)
            env.sim.forward()
        trial, history = run_trial(sim, registration, reference, jacobians.get("ransac"), "ransac",
                                   0., 0., args, output / "refinement", start_from_current=True,
                                   save_video=save_video)
        summary.update(refinement=trial, post_navigation_registration=history[0],
                       post_refinement_registration=history[-1],
                       adjustment_distance_cm=trial["forward_travel_cm"] + trial["backward_travel_cm"],
                       refinement_final_contacts=sim.contacts(), stage="complete")
        summary_path.write_text(json.dumps(summary, indent=2, default=lambda x: x.tolist()))
        panels = [cv2.cvtColor(reference, cv2.COLOR_RGB2BGR)]
        for name in ("initial_rgb", "final_rgb"):
            panels.append(cv2.imread(str(output / "refinement" / f"{name}.png")))
        titles = ["Rendered smoke reference" if args.rendered_reference_smoke else "Recorded reference",
                  "After navigation", "After visual refinement"]
        for panel, title in zip(panels, titles):
            cv2.rectangle(panel, (0, 0), (IMAGE_SIZE, 32), (25, 25, 25), -1)
            cv2.putText(panel, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
        cv2.imwrite(str(output / "comparison.png"), np.hstack(panels))
        print(f"Position error {trial['initial_position_error_cm']:.2f} -> "
              f"{trial['final_position_error_cm']:.2f} cm; {trial['status']}", flush=True)
        return summary
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=experiment_root() / DEFAULT_DATASET)
    parser.add_argument("--demo", default="demo_0")
    parser.add_argument("--all-demos", action="store_true", help="Run the recorded dataset without per-demo video")
    parser.add_argument("--workers", type=int, default=1, help="Independent simulator processes for --all-demos")
    parser.add_argument("--rendered-reference-smoke", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or (args.workers != 1 and not args.all_demos):
        parser.error("--workers requires --all-demos and a positive value")
    if args.all_demos and args.rendered_reference_smoke:
        parser.error("--all-demos requires recorded images")
    args.max_iterations, args.timeout = 12, 45.
    cv2.setNumThreads(1)
    kind = "batch" if args.all_demos else "rendered_smoke" if args.rendered_reference_smoke else "recorded"
    output = experiment_root() / "VisualServoing" / f"door_navigation_{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print(output, flush=True)
    if args.all_demos:
        from rby1_mobipi.experiments.navigation_benchmark import run_batch

        run_batch(args, output)
    else:
        run(args, output)


if __name__ == "__main__":
    main()
