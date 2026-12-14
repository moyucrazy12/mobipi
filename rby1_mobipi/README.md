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

## 7. Post-arrival refinement on the real RB-Y1

For pipeline calls, use the `/rby1/refine_navigation` action server. The
caller waits for successful Nav2 arrival, sends a `RefineNavigation` goal,
and advances to the policy only if the action returns `SUCCEEDED` and
`policy_ready: true`. The server does not subscribe to Nav2 goal status.
Build and source its interface in a ROS workspace separate from Conda.

```bash
source /opt/ros/jazzy/setup.bash
ROS_BUILD_ROOT=$(mktemp -d /tmp/rby1-refinement-ros.XXXXXX)
colcon --log-base "$ROS_BUILD_ROOT/log" build \
  --base-paths ros2/rby1_mobipi_interfaces \
  --build-base "$ROS_BUILD_ROOT/build" --install-base "$ROS_BUILD_ROOT/install"
source "$ROS_BUILD_ROOT/install/setup.bash"
PYTHONNOUSERSITE=1 /usr/bin/python3 -m rby1_mobipi.real.refinement_action \
  --camera-topic "$HEAD_RGB_TOPIC" --reference "$DEMO_NPZ" --trusted-wbc \
  --roi "$ROI_X" "$ROI_Y" "$ROI_W" "$ROI_H"
```

In another terminal with the same sourced interface, test the handoff after
arrival with a read-only goal.

```bash
ros2 action send_goal /rby1/refine_navigation \
  rby1_mobipi_interfaces/action/RefineNavigation '{execute_motion: false}'
```

The reference and calibration are selected when launching the server. Dry-run
can succeed as an action while returning `policy_ready: false`. Motion goals
require `execute_motion: true`, a measured `--calibration`, and an explicit
deployed `--guard`. The guard must also implement
`set_cancel_check(predicate)` and stop bounded moves when cancellation is
requested. The current checkout provides the action server and the guard
contract. It has no deployed robot motion guard.
If the guarded backend reports unverified or out-of-bounds motion, or the
server cannot verify that it stopped, the action aborts and the server rejects
further active goals until restart. A shutdown signal rejects new goals and
lets the in-flight goal enter its stop and verification path.

### Standalone diagnostics

Run from the MobiPi root with ROS 2 Jazzy and the existing lab navigation stack
sourced. Use the same Python 3.12 environment as Jazzy, with compatible NumPy
and OpenCV packages. Select a WBC demonstration by its local `sequence_*.npz`
path. Its first head frame and named head and torso joint values define the
reference. `--trusted-wbc` enables the pickle-backed WBC format for recordings
from your own work. A plain NPZ with `rgb`, `joint_names`, and `joint_pos` arrays
also works. Select a static-feature ROI as `x y width height` in the resized
224×224 RGB image. Match the live stream's field of view to the recording.

#### CubeInCup lab calibration

For automatic setup, give the tool the training HDF5 and the color of the
lab cube. Start with `--cube-color green`. The loader uses h5py to sample
up to eight first frames from `mask/train` and
verifies each against its original WBC recording for head and torso posture.
Keep those recordings accessible at the paths in the dataset. Alternatively,
pass one or more trusted first-frame NPZ paths with `--reference`.

The color-and-shape detector searches the whole 224×224 image. It selects one actual training frame
with an unambiguous cube detection near the median of the accepted training
centers. That frame's box center is the target and its recorded joints
define the posture. Live frames use the same color and shape settings. Use
the same options for calibration and deployment. Keep the physical cube
similar in apparent size and color to the reference. A same-color object
with a similar shape can still be mistaken for the cube, so inspect the
overlay during lab validation.

The existing manipulation demos give a target image and posture. Their base
odometry is nearly stationary within each take, so use separate measured
probes to calibrate the pixel-to-motion mapping.

```bash
automatic=(--camera-topic "$HEAD_RGB_TOPIC" --training-hdf5 "$TRAIN_HDF5"
           --trusted-wbc --cube-color green)

# Fit using the supervised probe format below.
PYTHONNOUSERSITE=1 /usr/bin/python3 -m rby1_mobipi.real.nav2_refinement \
  "${automatic[@]}" --fit-probes "$PROBES_JSON" --calibration "$CUBE_CALIBRATION_JSON"

# Start the read-only post-navigation action server.
PYTHONNOUSERSITE=1 /usr/bin/python3 -m rby1_mobipi.real.refinement_action \
  "${automatic[@]}" --calibration "$CUBE_CALIBRATION_JSON"
```

##### Standalone lab run without Nav2

Position the base manually and set the head and torso to the recording posture.
Source ROS 2 Jazzy and the lab driver workspace. Use the actual head color
`sensor_msgs/msg/Image` topic with acquisition timestamps and the recording's
field of view. The driver defaults are `/rby1/odom` and `/rby1/joint_states`.
The following commands run from the MobiPi checkout. A portable first-frame
NPZ needs only `rgb` (uint8 RGB), `joint_names` and `joint_pos` (radians).
It also works on Jazzy installations without h5py.

If the head camera is not published on ROS, read it from the lab ZMQ camera
server that the WBC policy runners use (`zmq` in `config/data_config_robot.yaml`
of `rby1-wbc`, currently `192.168.50.100:5555`, stream `head_rgb`). Replace
`--camera-topic ...` below with `--camera-zmq 192.168.50.100:5555`. Its frames
carry no acquisition time, so each frame is requested 0.1 s after the robot is
verified stationary and stamped at the request. Calibrations are bound to
`zmq://HOST:PORT/STREAM`; fit and use them with the same camera arguments.

```bash
source /opt/ros/jazzy/setup.bash
servo=(/usr/bin/python3 -m rby1_mobipi.real.nav2_refinement
       --camera-topic "${HEAD_RGB_TOPIC:?set the stamped head color topic}"
       --reference "${CUBE_REFERENCE_NPZ:?set the path to the recorded reference}" --cube-color green)
export PYTHONNOUSERSITE=1

# Read-only. Inspect cube_reference_and_live.png and the image error in refinement.json.
"${servo[@]}" --manual-start

# After collecting signed, measured probes as described below, fit once offline.
"${servo[@]}" --fit-probes "$PROBES_JSON" --calibration "$CUBE_CALIBRATION_JSON"

# Read-only. Print the first signed correction in cm and degrees.
"${servo[@]}" --manual-start --calibration "$CUBE_CALIBRATION_JSON"
```

In the first run, `hardware_calibration_required` means the images were compared
and a metric correction needs measured probes. `image_converged` means the cube
centers are within 1.5 pixels. Inspect both boxes. A similar-colored distractor
can satisfy this test. For a held-out check, move the base a measured distance
from the tape mark with the cube fixed. The proposed correction should point
back toward the mark. The controller applies gain and bounds to each step.

Once a guarded hardware backend has been deployed and verified, use a
single correction for the first active trial.

```bash
"${servo[@]}" --manual-start --mode active --steps 1 \
  --calibration "$CUBE_CALIBRATION_JSON" --guard "${LAB_GUARD:?set the deployed module:factory}"
```

Manual active mode acquires the guard, verifies the preset head and torso,
and observes the cube again after the correction. Each active run measures the current
error and checks clearance. A discrepancy above 4 pixels between the observed
and predicted cube center after a correction stops the run. With `--steps 1`,
`iteration_limit` means the one-step budget ended outside image tolerance.
The checkout supplies no physical guard. The in-tree scan merger can publish
clear ranges with both scanners disconnected, so its output alone is unsuitable
for clearance.

##### Live closed-loop servoing without calibration

`rby1_mobipi.real.live_servo` drives the base onto the reference cube view in
small, slow steps: verify stop and posture, compare a fresh head frame, step at
most 1 cm and 2 degrees at 1 cm/s and 1 deg/s, and repeat until the cube centre
is within 1.5 px. It starts from a pixel-per-motion prior fitted on lab runs near
the demo pose and refines it from each measured step, so no calibration file is
needed. Motion uses the RB-Y1 ROS 2 driver (`stream_control` and `cmd_vel`);
zero velocity is held between steps and on exit. It stops on a lost cube,
posture change, divergence, odometry loss, or more than 6 cm or 10 degrees from
the start by default. After navigation, size the total travel from the Nav2
goal tolerance with `--nav-tolerance XY_M YAW_RAD` or `--nav2-params FILE`:
the bounds are `--tolerance-margin` (default 1.5) times the tolerance, capped at
50 cm and 30 degrees. Pipelines can call `travel_limits(xy, yaw)` and pass the
result to `LiveServo`. `--max-travel-cm`, `--max-yaw-deg` and `--max-step-cm`
(at most 3) override explicitly. There is no
clearance check: keep the base area clear and the emergency stop in reach.
Without `--execute` it prints the first step only.

```bash
source /opt/ros/jazzy/setup.bash && source ../colcon_ws/install/setup.bash
servo=(/usr/bin/python3 -m rby1_mobipi.real.live_servo --cube-color green
       --camera-zmq localhost:5555 --reference "$CUBE_REFERENCE_NPZ")
"${servo[@]}"            # dry run
"${servo[@]}" --execute  # supervised motion
```

##### SDK replay in Docker

With the RB-Y1 SDK Python environment active, replay one saved dry-run
proposal on a running `rainbowroboticsofficial/rby1-sim` container. Publish its
SDK port to loopback only, for example `-p 127.0.0.1:55051:50051`. Use a private
display for the simulator if it needs one.

```bash
python -m rby1_mobipi.real.nav2_refinement sdk-sim \
  --container "$SIM_CONTAINER" --proposal "$DRY_RUN_DIR/refinement.json"
```

The command verifies the container through the local Docker daemon, sends a
bounded forward/yaw pulse, commands zero velocity, and records the measured
simulator odometry and post-stop drift. This is a one-shot replay with no live
camera feedback. Real-robot execution still uses the guarded backend contract.

##### Manual color tracker

Use the first head frame of an approved CubeInCup demonstration at the desired
pickup pose. In the 224×224 reference, choose one pixel on a saturated face of
the cube. Set the ROI to cover everywhere the cube is expected to appear after
navigation. With `--cube-seed X Y`, color is learned from the reference and the
cube centroid is tracked automatically in every live image. Keep the same cube
color, camera field of view, and head and torso posture. Missing or multiple
plausible color blobs stop the comparison. A single similar-color distractor
can still be mistaken for the cube, so inspect the overlay before trusting a
proposal. This tracker evaluates the pickup cube alone.

```bash
common=(--camera-topic "$HEAD_RGB_TOPIC" --reference "$DEMO_NPZ" --trusted-wbc
        --roi "$ROI_X" "$ROI_Y" "$ROI_W" "$ROI_H" --cube-seed "$CUBE_X" "$CUBE_Y")

# Manual stationary check. Inspect cube_reference_and_live.png and refinement.json.
PYTHONNOUSERSITE=1 /usr/bin/python3 -m rby1_mobipi.real.nav2_refinement \
  "${common[@]}" --manual-start

# After collecting signed, measured forward/yaw probes through the lab's
# existing supervised procedure, fit the new 2×2 centroid Jacobian offline.
PYTHONNOUSERSITE=1 /usr/bin/python3 -m rby1_mobipi.real.nav2_refinement \
  "${common[@]}" --fit-probes "$PROBES_JSON" --calibration "$CUBE_CALIBRATION_JSON"

# Preview corrections at a manually positioned, stationary pose.
PYTHONNOUSERSITE=1 /usr/bin/python3 -m rby1_mobipi.real.nav2_refinement \
  "${common[@]}" --manual-start --calibration "$CUBE_CALIBRATION_JSON"
```

The probe JSON format and motion limits are the same as below. Calibration must
show that forward and yaw can be distinguished from the two centroid
coordinates. Use the same `--cube-seed` when launching the ROS action server for
a post-Nav2 dry-run.

#### Scene matching after Nav2

The observer attaches to a specific existing Nav2 goal UUID. Start navigation
through the lab's existing workflow and obtain the UUID from the
`NavigateToPose` action status. This command subscribes to status, odometry,
joint states, and a stamped head image. Dry-run verifies a stationary base and
matching posture using those topics and produces one proposed correction. With
no calibration file it still logs the image match and reports that calibration
is required if a correction would be needed. Position the reference posture
through the existing lab workflow before dry-run.

```bash
PYTHONNOUSERSITE=1 /usr/bin/python3 -m rby1_mobipi.real.nav2_refinement \
  --goal-id "$GOAL_UUID" --camera-topic "$HEAD_RGB_TOPIC" \
  --reference "$DEMO_NPZ" --trusted-wbc --roi "$ROI_X" "$ROI_Y" "$ROI_W" "$ROI_H" \
  --calibration "$CALIBRATION_JSON"
```

For supervised hardware calibration, use the lab's approved motion interface in
a clear area with the reference posture. Collect before and after head RGB frames
for measured signed forward and yaw probes about the reference. Record signed
body-forward displacement in metres and body yaw displacement in radians,
measured from odometry or the lab localization system. A stationary
`--manual-start` run saves `initial_rgb.png` and the available odometry in
`refinement.json`. These can supply each end of a supervised probe even
before a calibration is available. Keep the cube fixed. Use positive forward
along the robot's initial heading and positive yaw for a left turn.
Probe magnitudes are
limited to 1 cm and 2° per sample. Use independent probes in both directions of
both axes and stop and verify the base before each capture. Store a JSON list of
objects with `before` and `after` image paths relative to the sample file,
`forward_m`, and `yaw_rad`. Replace the `--goal-id` argument above with
`--fit-probes "$PROBES_JSON"` to fit and save a new calibration offline. Collect
new measurements when the camera, reference, posture or ROI changes.

For a robot positioned manually, replace `--goal-id "$GOAL_UUID"` with
`--manual-start`. The node still verifies stationary odometry and the
reference posture. Pass a standalone RGB image as `--reference` with
`--reference-joints` pointing to a JSON object containing the recorded
`head_0`, `head_1`, and `torso_0` through `torso_5` positions in radians.
With a matching hardware calibration, `refinement.json` includes a
`motion_preview` in centimeters and degrees. The preview extrapolates the
local image model from one live frame for up to three steps and marks clearance
as unchecked.

Active use requires `--mode active --guard lab_module:factory` with the measured
calibration and a deployed guarded motion backend. The backend factory contract
is in `real/nav2_refinement.py`. It must own command arbitration and independently
enforce the motion bounds and deadline, verify fresh obstacle coverage across
the swept footprint including the rear, and handle EMO, faults and watchdog
expiry. The backend can use the provided head-only `FollowJointTrajectory`
callback after checking the head sweep. The in-tree velocity relay and merged
scan do not provide this active safety contract. Default limits are three
corrections and 1 cm translation per correction. `--steps` and
`--max-translation-m` can lower those limits. Diagnostics are written under
`experiment_results/VisualServoing/`.
