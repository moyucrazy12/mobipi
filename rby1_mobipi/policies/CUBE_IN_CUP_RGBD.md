# Cleaned CubeInCup RGB-D, relative 10D

Profile `relative_10d_cleaned60_rgbd_e50` adds right-wrist depth and its binary
validity mask to the existing head/wrist RGB and right-arm proprioception.
The RGB-only profiles are unchanged. No WBC deployment adapter is changed.
RoboMimic remains at the previously published team-fork commit
`62143ab7812a6d185d07033a843cd6f8e88c7c01`; no submodule changes are needed.

## Dataset

Use the single standalone `cube_in_cup_combined_cleaned60_rgbd_relative_10d.hdf5`.
It preserves the reviewed 60-demo RGB dataset's episode order, train/validation
assignments, timestamps, retained rows, proprioception and actions exactly.
Excluded: v1/demo_23 and v2/demo_6. There are 53 training / 7 validation episodes,
24,696 training / 3,089 validation windows, and 27,785 retained frames.
All windows use existing start/end padding within cleaned episode boundaries.
Targets remain fixed-anchor relative 10D (translation, two rotation columns,
binary gripper), with the anchor at the second observation. Stored absolute
pose9 targets are converted by the existing relative sequence loader; action
normalization is recomputed from cleaned TRAINING windows only and shared with
validation. No checkpoint statistics are reused.

SHA-256: c09b8e5930df25bbba47ac2342de01bf271f7f30e66045f8d636fa4992ff0db3
Size: 8905246764 bytes.

The companion `.verification.json` reports exhaustive raw-row RGB/depth and
timestamp alignment checks and byte-exact preservation of existing HDF5 fields.
The integration test independently recomputes training normalization and checks
beginning/middle/end padded labels in every episode of both splits.

## Depth contract and future live inference

`cube_depth.preprocess_depth` is the canonical preprocessing function. Input is
numeric `(224,224,1)` raw right-wrist depth, paired with RGB from the same recorded
observation. It returns:

- `right_wrist_depth`: float32 `(224,224,1)`, `clip(raw,0,1)`, with invalid=0.
- `right_wrist_depth_valid`: uint8 `(224,224,1)`, 1 for finite positive raw depth,
  0 for zero, negative, NaN or Inf. Valid raw depths above 1 saturate to 1 and
  retain validity=1. This is clipping, not background removal.

Use the same cutoff for every frame/demo and during live inference; never
normalize by a per-frame maximum or the first frame. No depth filling, crop,
resampling or RGB changes are introduced. No conversion to 8-bit depth occurs.

Units remain **unverified recorded units**, not confirmed metres. The trajectory
metadata contains FPS/joint names but no depth-unit scale. Available source
`rby1-wbc-sim-vr/rby1/video_streaming/zmq_receiver.py` forwards floating-point
frames unchanged, and `workers/image_handler.py:NPZSaving` preserves dtype.
The camera-side sender's depth-to-metre conversion is not available here.
The observed float32 values alone cannot establish metric units. Confirm that
sender's conversion before interpreting the cutoff as one metre or using a
new live stream. Do not silently apply a second depth-unit conversion.

Both keys are registered as native RoboMimic **depth modalities**, each with a
one-channel VisualCore / ResNet18Conv / SpatialSoftmax encoder. The mask is an
actual model input with its own encoder, not an unused HDF5 field. Native depth
processing preserves 0–1 magnitudes and changes HWC to CHW. Model conditioning is
`(B,2,1,224,224)` for each depth key; RGB conditioning is `(B,2,3,224,224)`.
For a future native RolloutPolicy caller supply the same preprocessed HWC keys
and existing RGB/proprioception keys; its native processing performs channel
conversion. A direct Algo caller must supply float32 BCHW temporal tensors.
Do not apply RGB's `/255` to depth or validity, or channel-convert twice.
Preserve the same camera association/alignment and two-frame history at inference.
No adapter implementation is included in this change.

## Teammate setup and training

These commands assume an existing MobiPi clone and Linux with a compatible
NVIDIA driver. Keep this environment separate from ROS. The PyTorch wheel pair
matches the local smoke environment and the
[official CUDA 12.8 wheel instructions](https://pytorch.org/get-started/previous-versions/).

```bash
set -e
git fetch origin
git switch feat/cube-in-cup-rgbd-e50
git pull --ff-only origin feat/cube-in-cup-rgbd-e50
git submodule sync -- external/robomimic
git submodule update --init external/robomimic

conda create -n cube-rgbd python=3.10 pip -y
conda activate cube-rgbd
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r rby1_mobipi/policies/configs/requirements-cube.txt
export PYTHONPATH="$PWD:$PWD/external/robomimic${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

# Download the HDF5 from internal OneDrive to this directory (outside the repo).
mkdir -p "$HOME/datasets/CubeInCup"
CUBE_RGBD_DATASET="$HOME/datasets/CubeInCup/cube_in_cup_combined_cleaned60_rgbd_relative_10d.hdf5"
printf '%s  %s\n' c09b8e5930df25bbba47ac2342de01bf271f7f30e66045f8d636fa4992ff0db3 "$CUBE_RGBD_DATASET" | sha256sum -c -

python -m rby1_mobipi.policies.cube_in_cup_experiments validate \
  --experiment relative_10d_cleaned60_rgbd_e50 --dataset "$CUBE_RGBD_DATASET"

# This is the training command; run only when ready. OUTPUT must not exist yet.
CUBE_RGBD_OUTPUT="$HOME/experiment_results/CubeInCup/rgbd_cleaned60_e50"
python -m rby1_mobipi.policies.cube_in_cup_experiments train \
  --experiment relative_10d_cleaned60_rgbd_e50 \
  --dataset "$CUBE_RGBD_DATASET" --output "$CUBE_RGBD_OUTPUT" --device cuda
```

In another terminal with this environment activated:

```bash
python -m tensorboard.main --logdir "$HOME/experiment_results/CubeInCup/rgbd_cleaned60_e50" --port 6006
```

Outputs: `OUTPUT/relative_10d_cleaned60_rgbd_e50/<timestamp>/` with `models/`,
`logs/` and `config.json`. Settings: 50 full-pass epochs, batch 8, Adam LR 1e-4,
2/16/8 horizons, DDIM 100/10, EMA .75, validation every epoch, checkpoints every
5 epochs and on best validation. Both loaders: 8 workers, pin_memory=true,
persistent_workers=true, prefetch_factor=2, spawn. There are 3,087 updates per
epoch (154,350 total). The launcher checks dataset SHA-256 and refuses an
existing output directory. It does not resume a previous RGB checkpoint.

## Verification

Local verification passed: all 60 episodes, RGB/depth row association and
timestamps, finite depth in [0,1], binary masks, exact RGB/proprioception/action
preservation, unchanged splits and reviewed boundaries, independent train-only
normalization, relative-action round trips, one CPU optimizer step with both
encoder branches updating, native checkpoint/EMA reload, and a validation batch.
The 3 RGB-D tests, 9 RGB experiment regressions and 4 recording-preparation tests
passed. Raw valid depth spans 0.0349–6.5535 recorded units; output depth spans
0–1, with 16.8576% invalid pixels.

## Reproduction and tests

Dataset creation reuses the already verified cleaned RGB HDF5 plus raw depth,
not untracked cleaning utilities. From a checkout with the same raw recording
paths available, write a NEW output path:

```bash
python -m rby1_mobipi.policies.prepare_cube_rgbd \
  --source /path/to/cube_in_cup_combined_cleaned60_relative_10d.hdf5 \
  --output /path/to/NEW/cube_in_cup_combined_cleaned60_rgbd_relative_10d.hdf5
python -m unittest discover -s tests -p test_cube_rgbd.py
CUBE_RGBD_DATASET=/path/to/cube_in_cup_combined_cleaned60_rgbd_relative_10d.hdf5 \
  python -m unittest discover -s tests -p test_cube_rgbd.py
```

The optional real-data test runs one CPU optimizer step at batch 1 with the full
production architecture and image resolution, verifies nonzero gradients and
parameter updates in BOTH depth and mask encoders, saves/loads a temporary native
checkpoint, and runs a validation batch. It does not invoke training or retain
checkpoints. CUDA execution and batch-8 GPU memory use require verification on
the teammate's RTX 5070; no CUDA device was available locally.

## Review candidate: left-filled depth without a mask

New profile: `relative_10d_cleaned60_depth_leftfill_e50`.
New dataset: `cube_in_cup_combined_cleaned60_depth_leftfill_relative_10d.hdf5`.
Size: 8720171629 bytes. SHA-256:
`06efe04ee922ae0388fd1310485e4e4ad1ea84371faab367613df3acb7283f9f`.
The original RGB and RGB-D-with-mask datasets/profiles are preserved.

This candidate changes only depth preparation and the depth observation schema:

1. Treat zero, negative, NaN and Inf as missing in the original depth image.
2. In EACH row, scan left to right and propagate the previous valid depth across
   holes. This matches RealSense `hole_filling_filter(0)`; it is not KNN, a
   neighborhood average, or temporal filtering.
3. Set remaining holes (leading gaps or rows without a valid left donor) to 1.
4. Clip to [0,1] and store float32 `(224,224,1)` depth.

`cube_depth.preprocess_depth_left_fill` implements this without requiring the
RealSense SDK during training or deployment. The NumPy implementation retains
recorded float32 precision; it does not round-trip via Z16. It was compared
against the actual SDK on all 743 frames of v2/demo_1, including exact agreement
on which holes remain before the fallback. Numeric differences from the SDK's
Z16 encoding are recorded in the SDK parity report outside Git.

The HDF5 and model receive `right_wrist_depth` ONLY: no
`right_wrist_depth_valid` observation or mask encoder. A residual-hole mask is
computed internally for diagnostics, not supplied to the model. RGB and all five
proprioception keys are unchanged. Values set to 1 are an imputation, not a
verified one-metre measurement; recorded metric units remain unverified.

The 60 demonstrations, 53/7 split, 27,785 frames, 24,696/3,089 train/validation
windows, cleaned endpoints and relative-10D targets stay unchanged. Training
normalization is recomputed by the existing loader from training windows only.
Settings remain 50 epochs, batch 8, Adam 1e-4, 2/16/8 horizons, DDIM 100/10, EMA
.75, eight workers per split, pin/persistent memory and prefetch 2, validation
every epoch, checkpoints every 5 epochs and on best validation. This is a new
architecture and must start from scratch, without a previous mask checkpoint.

Reproduce to a NEW output path:

```bash
python -m rby1_mobipi.policies.prepare_cube_rgbd \
  --depth-mode left-fill \
  --source /path/to/cube_in_cup_combined_cleaned60_relative_10d.hdf5 \
  --output /path/to/NEW/cube_in_cup_combined_cleaned60_depth_leftfill_relative_10d.hdf5
```

Future training command, **after review** (not executed during preparation):

```bash
python -m rby1_mobipi.policies.cube_in_cup_experiments train \
  --experiment relative_10d_cleaned60_depth_leftfill_e50 \
  --dataset /path/to/cube_in_cup_combined_cleaned60_depth_leftfill_relative_10d.hdf5 \
  --output /path/to/NEW/leftfill_training_results --device cuda
```

The WBC adapter's corresponding review change detects this new profile and uses
identical left filling and fallback, with one depth key. RGB-only policies remain supported. The updated runner rejects older
mask-based checkpoints instead of synthesizing a mask. It needs this matching
WBC update before a future left-fill checkpoint can be deployed.
