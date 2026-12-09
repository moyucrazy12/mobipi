"""Prepare task datasets through one CLI without moving recordings."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

import h5py
import numpy as np

from rby1_mobipi.policies.prepare_cube_in_cup import ACTION_SPEC, CAMERAS, _finite, load_recording


TASK_CAMERAS = {
    "CubeInCup": CAMERAS,
    "CupOnTray": {"left_wrist_rgb": "left_wrist_rgb", "right_wrist_rgb": "wrist_rgb"},
    "CloseDrawer": {"head_rgb": "head_rgb", "left_wrist_rgb": "left_wrist_rgb"},
}
TASK_ARMS = {"CubeInCup": "right", "CupOnTray": "right", "CloseDrawer": "left"}
PROPRIOCEPTION = ("joint_pos", "joint_vel", "ee_pos", "ee_quat", "gripper_width")
TASK_MODULES = {
    "CloseDrawerLeft": "robomimic.scripts.prepare_rby1_dp_dataset",
    "CloseSingleDoor": "robomimic.scripts.prepare_rby1_115d_dataset",
    "TurnOnFaucet": "rby1_mobipi.policies.prepare_faucet_dp",
}


def recordings(source, excluded, skip_incomplete):
    """Read organized demos or recorder session sequences in place."""
    if (source / "recordings").is_dir():
        source = source / "recordings"
    organized = [p for p in source.glob("demo_*") if p.is_dir() and re.fullmatch(r"demo_\d+", p.name)]
    raw = [p for pattern in ("session_*/sequence_*", "sequence_*") for p in source.glob(pattern)
           if p.is_dir() and re.fullmatch(r"(?:session_\d+/)?sequence_\d+", p.relative_to(source).as_posix())]
    if organized and raw:
        raise ValueError("Select either organized recordings or raw sessions")
    paths = sorted(organized or raw, key=lambda p: tuple(map(int, re.findall(
        r"\d+", p.relative_to(source).as_posix()))))
    if not paths or set(excluded) - {p.relative_to(source).as_posix() for p in paths}:
        raise ValueError("No recordings found, or an exclusion does not match a recording")
    return [p for p in paths if p.relative_to(source).as_posix() not in excluded
            and (not skip_incomplete or len(list(p.glob("*.npz"))) == 1)]


def export_wbc(demos, output, source_color_order, manifest=None, valid_ratio=.1, seed=2026,
            *, task, preview=False):
    output = output.expanduser().resolve()
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"Output or unfinished conversion already exists: {output}")
    if len(demos) < (1 if preview else 2) or not 0 < valid_ratio < 1 or source_color_order not in ("rgb", "bgr"):
        raise ValueError("Training export needs at least two recordings; preview needs one. "
                         "Use a validation ratio in (0,1) and rgb/bgr source order.")
    cameras = TASK_CAMERAS[task]
    arm = TASK_ARMS[task]
    gripper = ("left", "right").index(arm)
    start = gripper * 7
    position, quaternion = f"{arm}_ee_pos", f"{arm}_ee_quat"
    action_spec = dict(ACTION_SPEC, arm=arm, source=f"recorded action[t][{start}:{start + 7}]")
    origins = {}
    if manifest:
        with manifest.open(newline="") as stream:
            origins = {Path(r["recording"]).name: r["original_sequence"]
                       for r in csv.DictReader(stream) if r["status"] == "included"}
    count = 0 if preview else min(len(demos) - 1, max(1, int(np.ceil(len(demos) * valid_ratio))))
    valid = set(np.random.default_rng(seed).choice(len(demos), count, replace=False).tolist())
    masks = {"train": [], "valid": []}
    report = dict(dataset=str(output), episodes=len(demos), samples=0, action_dim=7,
                  cameras=list(cameras), source_color_order=source_color_order, split_seed=seed,
                  task=task, preview=preview)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(partial, "x") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps(dict(env_name=task, type=None,
            env_kwargs={}, real_robot=True, offline_only=True))
        data.attrs.update(action_spec=json.dumps(action_spec), quaternion_order="wxyz",
                          color_order="rgb", source_color_order=source_color_order,
                          split=("preview; no validation episodes" if preview
                                 else "whole episodes; overlapping sessions, not unseen-session validation"),
                          rewards="zero placeholders; dones mark recording boundaries, not verified success")
        for index, directory in enumerate(demos):
            metadata, rows = load_recording(directory)
            n = len(rows)
            raw = _finite(np.stack([r["action"] for r in rows]), directory.name)
            if raw.shape != (n, 20) or raw.dtype != np.float32:
                raise ValueError(f"{directory}: expected recorded float32 (N,20) actions")
            times = _finite([r["timestamp"] for r in rows], "timestamps")
            if not np.all(np.diff(times) > 0):
                raise ValueError(f"{directory}: timestamps must increase; no resampling is performed")
            joints = [metadata["joint_names"].index(f"{arm}_arm_{j}") for j in range(7)]
            observations = {key: _finite(np.stack([r["obs"][key] for r in rows]), key)
                            for key in ("joint_pos", "joint_vel", position, quaternion, "grippers_width")}
            if not np.allclose(np.linalg.norm(observations[quaternion], axis=1), 1, atol=1e-3):
                raise ValueError(f"{directory}: {arm}-arm quaternions are not normalized")
            name = f"demo_{index}"
            ep = data.create_group(name)
            ep.attrs.update(num_samples=n, source_recording=str(directory),
                            original_sequence=origins.get(directory.name,
                                f"{directory.parent.name}/{directory.name}"
                                if directory.name.startswith("sequence_") else directory.name),
                            recording_metadata=json.dumps(metadata), nominal_fps=metadata["fps"])
            ep.create_dataset("actions", data=raw[:, start:start + 7], compression="lzf")
            ep.create_dataset("timestamps", data=times)
            ep.create_dataset("rewards", data=np.zeros(n, dtype=np.float32))
            done = np.zeros(n, dtype=np.uint8); done[-1] = 1
            ep.create_dataset("dones", data=done)
            obs = ep.create_group("obs")
            proprioception = {
                f"{arm}_joint_pos": observations["joint_pos"][:, joints],
                f"{arm}_joint_vel": observations["joint_vel"][:, joints],
                position: observations[position],
                quaternion: observations[quaternion],
                f"{arm}_gripper_width": observations["grippers_width"][:, gripper:gripper + 1],
            }
            for key, values in proprioception.items():
                obs.create_dataset(key, data=values, compression="lzf")
            for target, camera in cameras.items():
                images = None
                for t, row in enumerate(rows):
                    path = (directory / row["obs"][camera]).resolve()
                    if not path.is_relative_to(directory.resolve()):
                        raise ValueError(f"Camera path escapes recording: {path}")
                    with np.load(path, allow_pickle=False) as archive:
                        image = archive["frame"]
                    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                        raise ValueError(f"{path}: expected uint8 HWC color image")
                    if source_color_order == "bgr":
                        image = image[..., ::-1]
                    if images is None:
                        images = obs.create_dataset(target, shape=(n, *image.shape), dtype=np.uint8,
                                                    chunks=(1, *image.shape), compression="lzf")
                    if image.shape != images.shape[1:]:
                        raise ValueError(f"{path}: changing image dimensions")
                    images[t] = image
                images.attrs.update(color_order="rgb", source_camera=camera)
            masks["valid" if index in valid else "train"].append(name)
            report["samples"] += n
            print(f"Converted {directory.name}: {n} samples", flush=True)
        for split, names in masks.items():
            f.create_dataset("mask/" + split, data=np.asarray(names, dtype="S"))
        data.attrs.update(total=report["samples"], conversion_complete=True)
    if output.exists():
        raise FileExistsError(output)
    output.hardlink_to(partial)
    partial.unlink()
    report["split"] = {k: len(v) for k, v in masks.items()}
    return report


def training_config(task, dataset, config_path):
    template = Path(__file__).with_name("configs") / "cube_relative_10d_cleaned60_e50.json"
    config = json.loads(template.read_text())
    arm = TASK_ARMS[task]
    config["experiment"]["name"] = f"{task.lower()}_relative_10d_e50"
    config["experiment"]["env_meta_update_dict"] = {}
    config["train"]["data"] = [{"path": str(dataset.resolve()), "do_eval": False}]
    config["train"]["output_dir"] = str(config_path.resolve().parent / "train")
    config["observation"]["modalities"]["obs"].update(
        low_dim=[f"{arm}_{key}" for key in PROPRIOCEPTION], rgb=list(TASK_CAMERAS[task]))
    # The pinned RoboMimic CLI uses Adam by default and rejects an explicit optimizer_type key.
    config["algo"]["optim_params"]["policy"].pop("optimizer_type", None)
    config["algo"]["relative_actions"].update(
        arm=arm, observation_keys=[f"{arm}_ee_pos", f"{arm}_ee_quat"])
    return config


def main(argv=None):
    task_args = argparse.ArgumentParser(add_help=False)
    task_args.add_argument("--task", choices=(*TASK_CAMERAS, *TASK_MODULES), required=True)
    parser = argparse.ArgumentParser(description=__doc__, parents=[task_args])
    parser.add_argument("--source", type=Path, help="WBC recordings directory or 7-D HDF5 for relative_10d")
    parser.add_argument("--output", type=Path, help="New HDF5 output")
    parser.add_argument("--source-color-order", choices=("rgb", "bgr"))
    parser.add_argument("--action-representation", choices=("recorded_7d", "relative_10d"),
                        default="recorded_7d", help="relative_10d converts a prepared 7-D HDF5")
    parser.add_argument("--training-config", type=Path, help="Write a new 50-epoch config with relative_10d")
    parser.add_argument("--preview", action="store_true", help="WBC inspection export without validation")
    parser.add_argument("--exclude", action="append", default=[], help="Recording path relative to source")
    parser.add_argument("--skip-incomplete", action="store_true", help="Skip missing or ambiguous NPZ recordings")
    parser.add_argument("--manifest", type=Path, help="Existing recording provenance CSV")
    parser.add_argument("--valid-ratio", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.epilog = "For simulated tasks, use --task TASK --help to see that recipe's arguments."
    input_args = sys.argv[1:] if argv is None else argv
    if not input_args or input_args == ["--help"] or input_args == ["-h"]:
        parser.print_help()
        return int(not input_args)
    task, remaining = task_args.parse_known_args(input_args)
    if task.task in TASK_MODULES:
        return subprocess.call([sys.executable, "-m", TASK_MODULES[task.task], *remaining])
    args = parser.parse_args(input_args)
    if args.action_representation == "relative_10d":
        if args.source is None or args.output is None:
            parser.error("relative_10d requires --source pointing to a prepared 7-D HDF5 and --output")
        if (args.source_color_order or args.preview or args.exclude or args.skip_incomplete
                or args.manifest or args.valid_ratio != .1 or args.seed != 2026):
            parser.error("relative_10d preserves the source HDF5 images, demos and splits")
        from rby1_mobipi.policies.cube_in_cup_experiments import prepare

        with h5py.File(args.source.expanduser(), "r") as stream:
            env = json.loads(stream["data"].attrs["env_args"])
            if not len(stream["mask/train"]) or not len(stream["mask/valid"]):
                parser.error("Training requires both train and validation episodes")
        if env["env_name"] != args.task:
            parser.error(f"Source HDF5 is for {env['env_name']}, expected {args.task}")
        arm = TASK_ARMS[args.task]
        obs_keys = (*(f"{arm}_{key}" for key in PROPRIOCEPTION), *TASK_CAMERAS[args.task])
        config_path = args.training_config.expanduser() if args.training_config else None
        output = args.output.expanduser()
        if config_path and (config_path.exists() or config_path.resolve() == output.resolve()):
            raise FileExistsError(config_path)
        report = prepare("relative_10d", args.source.expanduser(), output, obs_keys=obs_keys, arm=arm)
        if config_path:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with config_path.open("x") as stream:
                json.dump(training_config(args.task, output, config_path), stream, indent=4)
                stream.write("\n")
            report["training_config"] = str(config_path.resolve())
        print(json.dumps(report, indent=2))
        return 0
    if args.source is None or args.output is None or args.source_color_order is None:
        parser.error("WBC tasks require --source, --output and --source-color-order")
    if args.training_config:
        parser.error("--training-config requires --action-representation relative_10d")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    source = args.source.expanduser().resolve()
    demos = recordings(source, args.exclude, args.skip_incomplete)
    candidates = [source / "recordings_manifest.csv", source.parent / "recordings_manifest.csv"]
    if demos:
        candidates.insert(0, demos[0].parent / "recordings_manifest.csv")
    manifest = args.manifest or next((p for p in candidates if p.is_file()), None)
    report = export_wbc(demos, args.output, args.source_color_order, manifest=manifest,
                        valid_ratio=args.valid_ratio, seed=args.seed, task=args.task, preview=args.preview)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
