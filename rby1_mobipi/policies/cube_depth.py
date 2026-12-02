"""Fixed right-wrist depth preprocessing shared by conversion and future inference."""
import numpy as np

DEPTH_KEYS = ('right_wrist_depth', 'right_wrist_depth_valid')
DEPTH_SPEC = dict(version=1, source_camera='wrist_depth', cutoff=1.0,
    units='recorded units; metre conversion unverified', shape=[224, 224, 1],
    validity='finite and strictly positive BEFORE clipping; values above cutoff remain valid',
    normalization='clip(depth, 0, 1); invalid=0; no per-frame normalization')


def preprocess_depth(frame):
    """Return float32 HWC depth and uint8 HWC validity, without changing input."""
    frame = np.asarray(frame)
    if frame.shape != (224, 224, 1) or frame.dtype.kind not in 'fui':
        raise ValueError(f'Expected numeric (224,224,1) depth, got {frame.shape}/{frame.dtype}')
    valid = np.isfinite(frame) & (frame > 0)
    depth = np.clip(np.where(valid, frame, 0), 0, 1).astype(np.float32)
    return depth, valid.astype(np.uint8)

# Stateless equivalent of librealsense hole_filling_filter(0): left-to-right,
# in each row, copy the already-filled left pixel into a missing pixel.
LEFT_FILL_KEYS = ('right_wrist_depth',)
LEFT_FILL_SPEC = dict(version=2, source_camera='wrist_depth', cutoff=1.0,
    units='recorded units; metre conversion unverified', shape=[224,224,1],
    filling='librealsense mode 0 equivalent: propagate valid depth from left within each row',
    fallback='remaining invalid pixels become 1.0', validity_input=False,
    normalization='clip(filled_depth, 0, 1); no per-frame normalization',
    implementation='numpy row-wise forward fill; preserves float32 recorded precision')


def preprocess_depth_left_fill(frame):
    """Return filled float32 HWC depth and remaining-hole mask for diagnostics only.

    Leading holes and entirely missing rows have no left donor and become 1.
    No cross-row, RGB-guided or temporal filling; no validity input to the model.
    """
    frame = np.asarray(frame)
    if frame.shape != (224,224,1) or frame.dtype.kind not in 'fui':
        raise ValueError(f'Expected numeric (224,224,1) depth, got {frame.shape}/{frame.dtype}')
    valid = np.isfinite(frame) & (frame > 0)
    clean = np.where(valid, frame, 0).astype(np.float32)
    columns = np.arange(224)[None,:,None]
    donors = np.maximum.accumulate(np.where(valid, columns, 0), axis=1)
    filled = np.take_along_axis(clean, donors, axis=1)
    remaining = filled <= 0
    return np.clip(np.where(remaining, 1., filled), 0, 1).astype(np.float32), remaining.astype(np.uint8)
