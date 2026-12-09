# RB-Y1 simulation workflows

For existing feature branches and coding agents, see [MIGRATION.md](MIGRATION.md).

`demos/` contains door, drawer and faucet planners and dataset tools; `robot/`
contains shared controllers and simulation/task adapters; `policies/` contains
faucet preparation/evaluation; `pipeline/` connects these to MobiPi. RoboCasa
supplies tasks, MimicGen supplies augmentation, and RoboMimic supplies Cartesian
Diffusion Policy training/inference. Generic scene scoring, base-pose selection
and navigation remain in `mobipi/`.

## Setup and configurations

Follow the root [installation guide](../README.md) for Conda, RoboCasa assets,
MimicGen, RoboMimic and CUDA dependencies. Keep this environment separate from ROS.
From the repository root, with simulation dependencies installed:

```bash
git submodule update --init --recursive
conda activate mobipi
python -m pip install --no-deps -e .
export PYTHONPATH="$PWD:$PWD/external/robomimic:$PWD/external/mimicgen:$PWD/external/robocasa${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export RBY1_EXPERIMENT_ROOT="$PWD/../experiment_results"
export CONTROLLER="$PWD/assets/robosuite/controllers/config/robots/default_rby1_whole_body_ik.json"
export CONFIG_DIR="/path/to/private/team/configs"
```

Obtain experiment JSON files from the team's private OneDrive folder; ask a team
member for access. Keep their contents unchanged and pass local paths explicitly:

| File | Use |
|---|---|
| `faucet_config.json` | Faucet environment, motion, safety limits and MimicGen task specification |
| `faucet_mimicgen_diverse_config.json` | Faucet batch augmentation |
| `faucet_relative_cartesian_dp.json` | Faucet dataset checks and relative pose9 + gripper training |
| `faucet_relative_cartesian_dp_extended.json` | Optional extended faucet training |
| `CloseSingleDoor_RBY1_surface_layout1_115mg.json` | Native door MimicGen generation |
| `CloseDrawerLeft_RBY1_300mg.json` | Native drawer MimicGen generation |

Also obtain the matching door/drawer Diffusion Policy JSON for the selected
absolute or relative Cartesian experiment. Match observation keys, cameras,
controller and action type to the dataset/checkpoint. Override historical
artifact paths explicitly; moving JSON does not convert stored artifacts.

Robot, gripper and controller definitions remain in
[`assets/robosuite/`](../assets/robosuite/README.md) as installation/runtime assets.
The model name `RBY1` does not establish the physical hardware revision. The
working faucet profile uses a fixed mount and floating root. Mobile execution
needs `RBY1MobileBase` and matching assets: install that profile in a separate
environment with `assets/robosuite/install_rby1.sh /path/to/environment`.

## 1. Scripted demonstrations

Use new output directories. Door/drawer use the left arm and require the mobile
model profile (`mobilebase0_center`); faucet uses the right arm and its fixed-mount
profile. Run these task groups in their matching environments. The door planner
opens a MuJoCo viewer and needs a working display.

```bash
python -m rby1_mobipi.demos.collect_close_door_demos --controller "$CONTROLLER" --count 1 --max-attempts 1 --output data/door_seeds
python -m rby1_mobipi.demos.collect_close_drawer_demos --controller "$CONTROLLER" --count 1 --max-attempts 1 --output data/drawer_seeds
python -m rby1_mobipi.demos.gather_demos_hdf5 --input data/drawer_seeds --output data/drawer_source.hdf5
python -m rby1_mobipi.demos.collect_faucet_demos --config "$CONFIG_DIR/faucet_config.json" --output data/faucet_seed --count 1 --max-attempts 1
```

## 2. MimicGen

Faucet preparation adds task boundaries while preserving executed targets:

```bash
python -m rby1_mobipi.demos.faucet_pipeline prepare --source data/faucet_seed/seeds.hdf5 --output data/faucet_source.hdf5
python -m rby1_mobipi.demos.faucet_pipeline generate --config "$CONFIG_DIR/faucet_config.json" --source data/faucet_source.hdf5 --output data/faucet_mg_one --target-successes 1 --max-attempts 1
python -m rby1_mobipi.demos.faucet_pipeline validate --prepared --source data/faucet_mg_one/generated.hdf5
```

For resumable batches, supply both configs initially; `--resume` reuses settings
stored in the output manifest:

```bash
python -m rby1_mobipi.pipeline.collect --task TurnOnSinkFaucet --seed-config "$CONFIG_DIR/faucet_config.json" --augmentation-config "$CONFIG_DIR/faucet_mimicgen_diverse_config.json" --seeds 10 --augment 100 --output data/faucet_batch
```

Native drawer multistyle preparation modifies its input. Work on a copy:

```bash
cp data/drawer_source.hdf5 data/drawer_prepared.hdf5
python -m mimicgen.scripts.prepare_src_dataset_multistyle --dataset data/drawer_prepared.hdf5 --manifest data/drawer_seeds/manifest.csv --env-interface MG_RBY1_CloseDrawerLeft --contact-signal stage_contact_drawer
python -m mimicgen.scripts.generate_dataset --config "$CONFIG_DIR/CloseDrawerLeft_RBY1_300mg.json" --source data/drawer_prepared.hdf5 --folder data/drawer_mg --num_demos 1
```

Door uses `MG_RBY1_CloseSingleDoor`, `stage_contact_door`, and the door config.
Use `--help` for layout, style and collection options.

## 3. Training datasets

### CloseDrawer WBC recordings with the CubeInCup training recipe

This recipe uses physical WBC NPZ recordings with the left arm acting and
head and left-wrist RGB. The exporter reads the recordings in place. The
second command preserves the episode splits and writes the relative 10-D
dataset and a 50-epoch RGB training config. Use the existing MobiPi Python
environment and initialize the pinned RoboMimic submodule.

```bash
git submodule update --init external/robomimic
conda activate mobipi
export PYTHONPATH="$PWD:$PWD/external/robomimic${PYTHONPATH:+:$PYTHONPATH}"

RECORDINGS=/path/to/closedrawer/recordings
RESULTS=../experiment_results/CloseDrawer
mkdir -p "$RESULTS"
RUN=$(mktemp -d "$RESULTS/run.XXXXXX")

python -m rby1_mobipi.policies.prepare_dataset --task CloseDrawer \
  --source "$RECORDINGS" --source-color-order bgr --output "$RUN/recorded_7d.hdf5"
python -m rby1_mobipi.policies.prepare_dataset --task CloseDrawer \
  --action-representation relative_10d --source "$RUN/recorded_7d.hdf5" \
  --output "$RUN/relative_10d.hdf5" --training-config "$RUN/train.json"

python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"' &&
python -m robomimic.scripts.train --config "$RUN/train.json"
```

Set `--source-color-order rgb` for recordings that already store RGB. The
source can be a single `session_NNN` directory, a parent of session directories,
or an organized directory of `demo_N` recordings. Use `--exclude` with a
recording path relative to the source to exclude a specific take. Checkpoints
and training logs go under `$RUN/train`. Training and validation use the
dataset offline.

Faucet preparation needs the original 100-episode, multi-source collection:

```bash
python -m rby1_mobipi.policies.prepare_faucet_dp --source "$FAUCET_GENERATED" --output data/faucet_policy.hdf5 --config "$CONFIG_DIR/faucet_relative_cartesian_dp.json"
```

For door/drawer, render observations, then add Cartesian commands and train/valid
masks. The rendered file is written beside the input dataset:

```bash
python -m robomimic.scripts.dataset_states_to_obs --dataset "$DRAWER_GENERATED" --output_name drawer_im128.hdf5 --camera_names robot0_head_camera robot0_left_eye_in_hand --camera_height 128 --camera_width 128 --done_mode 2 --num_procs 1
python -m robomimic.scripts.prepare_rby1_dp_dataset --dataset "$DRAWER_RENDERED" --output data/drawer_policy.hdf5 --valid-ratio 0.1
```

### CubeInCup NPZ recordings

Use `prepare_cube_in_cup` for the recorded 7-D **right-arm** policy. It accepts
a directory containing `session_*/sequence_*`, an existing `recordings/` directory,
or its parent. Sessions are ordered numerically and moved into `recordings/demo_1`,
`demo_2`, etc.; their internal filenames and camera references remain intact.
`--exclude session_004/sequence_009` and `--skip-incomplete` quarantine unwanted
sequences under `excluded/`. A CSV preserves the original session/sequence names.
Existing recordings are reused without moving them again.

```bash
python -m rby1_mobipi.policies.prepare_cube_in_cup --source "$RECORDINGS_DIR" --output "$DATASET" --source-color-order bgr --manifest "$RECORDING_MANIFEST"
python -m robomimic.scripts.train --config "$CUBE_DP_CONFIG" --dataset "$DATASET"
```

The manifest argument is optional when the organizer created the CSV. Supply a
new HDF5 output; an interrupted conversion remains as `.partial` for inspection.
The current recorder's ZMQ receiver stores BGR color frames, so select `bgr` to
store RGB; select `rgb` for recordings already in RGB. Images retain their source
resolution. Only head/right-wrist color and right-arm proprioception are written;
depth, left-wrist images, left-arm and head action channels are omitted.

Actions are copied exactly from `action[t][7:14]`: position deltas in metres,
extrinsic XYZ Euler deltas in radians, and future absolute gripper width in metres.
Quaternions remain wxyz; timestamps and row order are preserved without resampling.
Use native Diffusion Policy with `action_keys=["actions"]`, min/max normalization,
and `algo.relative_actions.enabled=false`; these are not the faucet pose9 labels.
The generated whole-episode train/valid split is not an unseen-session benchmark.
Rewards are zero placeholders and terminal flags mark recording boundaries.
Disable simulated rollouts and set dataset `do_eval=false` for this offline data.
Deployment needs a consumer explicitly selecting the right arm: the separate
WBC worker currently interprets a 7-D prediction as a left-arm command.

## 4. Diffusion Policy training

Use matching external configs. Native RoboMimic retains the absolute/relative
Cartesian algorithms, normalization, gripper prediction and EMA:

```bash
python -m robomimic.scripts.train_rby1 --config "$CONFIG_DIR/faucet_relative_cartesian_dp.json" --dataset data/faucet_policy.hdf5
python -m robomimic.scripts.train_rby1 --config "$DOOR_DP_CONFIG" --dataset "$DOOR_POLICY_DATASET"
python -m robomimic.scripts.train --config "$DRAWER_DP_CONFIG" --dataset data/drawer_policy.hdf5
```

## 5. Checkpoint evaluation

Set artifact variables to matching files. Check inference, then run a bounded
faucet rollout in a new output directory:

```bash
python -m rby1_mobipi.policies.evaluate_faucet_dp --checkpoint "$CHECKPOINT" --dataset "$DATASET" --check-only --device cpu --output /tmp/faucet_check
python -m rby1_mobipi.policies.evaluate_faucet_dp --checkpoint "$CHECKPOINT" --dataset "$DATASET" --task-config "$CONFIG_DIR/faucet_config.json" --seeds 0 --max-steps 3 --device cpu --output /tmp/faucet_rollout
python -m robomimic.scripts.evaluate_rby1_rollouts --checkpoint "$DRAWER_CHECKPOINT" --episodes 1 --horizon 3 --output-dir /tmp/drawer_rollout
```

See [native Cartesian policy options](../external/robomimic/docs/rby1_cartesian_diffusion_policy.md)
for door/drawer evaluation.

## 6. Complete MobiPi pipeline

In the mobile-model environment, supply matching policy and scene artifacts:

```bash
python -m rby1_mobipi.pipeline.run --task close_drawer --checkpoint "$CHECKPOINT" --dataset "$DATASET" --scene-dir "$SCENE_DIR" --skip-detection
```

`SCENE_DIR` needs `pc.ply` and its trained 3DGS model. Scene scoring requires CUDA.
Mobilization supports `close_drawer` and `close_microwave`. Faucet supports
collection, augmentation, training and evaluation. The fixed-mount faucet
environment cannot validate mobile navigation.
`python -m rby1_mobipi.pipeline.evaluate --help` lists batch evaluation options.

Essential dataset/control guards:

```bash
RBY1_TEST_CONFIG="$CONFIG_DIR/faucet_config.json" python -m unittest discover -s tests
```

Without `RBY1_TEST_CONFIG`, the two simulator checks are skipped; dataset and
termination guards still run.

CubeInCup comparison policies: [experiment guide](CUBE_IN_CUP_EXPERIMENTS.md).
