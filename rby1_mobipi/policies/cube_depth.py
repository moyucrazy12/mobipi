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
