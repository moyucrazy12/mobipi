"""Exercise the CloseDrawer WBC export and native relative-action training loader."""
import json

import h5py
import numpy as np
from robomimic.config import config_factory

from rby1_mobipi.policies.cube_in_cup_experiments import load_training_data
from rby1_mobipi.policies.prepare_dataset import main


def test_close_drawer_preparation(tmp_path):
    source = tmp_path / "session_016"
    intermediate = tmp_path / "recorded.hdf5"
    output = tmp_path / "relative.hdf5"
    config_path = tmp_path / "train.json"
    joint_names = [f"{arm}_arm_{i}" for arm in ("right", "left") for i in range(7)]
    for sequence in (10, 2):
        folder = source / f"sequence_{sequence:03d}"
        folder.mkdir(parents=True)
        rows = []
        for t in range(3):
            obs = {
                "joint_pos": np.arange(14, dtype=np.float32),
                "joint_vel": np.zeros(14, dtype=np.float32),
                "left_ee_pos": np.array([t * .03, 0, 0]),
                "left_ee_quat": np.array([1., 0, 0, 0]),
                "grippers_width": [.08, 0.],
            }
            for camera in ("head_rgb", "left_wrist_rgb"):
                (folder / camera).mkdir(exist_ok=True)
                frame = f"{camera}/frame_{t}.npz"
                np.savez(folder / frame, frame=np.full((16, 16, 3), [10, 20, 30], dtype=np.uint8))
                obs[camera] = frame
            action = np.zeros(20, dtype=np.float32)
            action[0] = .03 if t < 2 else 0.
            action[6], action[13] = ([.08, 0, .08][t], 0.)
            rows.append(dict(obs=obs, action=action, timestamp=t / 10))
        np.savez(folder / "trajectory.npz", arr_0=rows, trajectory_metadata=dict(
            num_actions=len(rows), fps=10, joint_names=joint_names))

    assert main(["--task", "CloseDrawer", "--source", str(source), "--output",
                 str(intermediate), "--source-color-order", "bgr"]) == 0
    assert main(["--task", "CloseDrawer", "--action-representation", "relative_10d",
                 "--source", str(intermediate), "--output", str(output),
                 "--training-config", str(config_path)]) == 0

    with h5py.File(output) as converted, h5py.File(intermediate) as raw:
        for split in ("train", "valid"):
            np.testing.assert_array_equal(converted[f"mask/{split}"][:], raw[f"mask/{split}"][:])
        episode = converted["data/demo_0"]
        assert episode.attrs["original_sequence"] == "session_016/sequence_002"
        np.testing.assert_array_equal(episode["actions_gripper"][:, 0], [-1, 1, -1])
        np.testing.assert_allclose(episode["actions_eef_cmd"][:, 0], [.03, .06, .06])
        np.testing.assert_array_equal(episode["obs/left_joint_pos"][0], np.arange(7, 14))
        np.testing.assert_array_equal(episode["obs/left_wrist_rgb"][0, 0, 0], [30, 20, 10])

    config = config_factory("diffusion_policy")
    with config.values_unlocked():
        config.update(json.loads(config_path.read_text()))
    assert config.train.num_epochs == 50 and config.algo.relative_actions.arm == "left"
    assert not config.experiment.rollout.enabled
    train, valid = load_training_data(config)
    valid.set_action_normalization_stats(train.get_action_normalization_stats())
    for split in (train, valid):
        assert len(split) == 3
        assert split[1]["actions"].shape == (16, 10)
        assert {"head_rgb", "left_wrist_rgb"} <= set(split[1]["obs"])
