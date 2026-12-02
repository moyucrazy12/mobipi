"""Add aligned raw depth to an immutable, reviewed cleaned RGB dataset."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np

from .cube_depth import (DEPTH_KEYS, DEPTH_SPEC, preprocess_depth, LEFT_FILL_KEYS,
                         LEFT_FILL_SPEC, preprocess_depth_left_fill)
from .cube_in_cup_experiments import OBS_KEYS, sha256, split_names
from .prepare_cube_in_cup import load_recording


def prepare(source, output, depth_mode="raw-mask"):
    if depth_mode not in ("raw-mask", "left-fill"):
        raise ValueError(depth_mode)
    filled_mode = depth_mode == "left-fill"
    depth_keys = LEFT_FILL_KEYS if filled_mode else DEPTH_KEYS
    spec = LEFT_FILL_SPEC if filled_mode else DEPTH_SPEC
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or any(p.exists() for p in (output, output.with_suffix('.sha256'), output.with_suffix('.verification.json'))):
        raise FileExistsError(output)
    source_hash = sha256(source)
    with h5py.File(source, 'r') as f:
        manifest = json.loads(f.attrs['cleaning_manifest'])
        entries = [e for e in manifest['episodes'] if e.get('include', True)]
        if f.attrs['cleaning_review_status'] != 'confirmed' or len(entries) != 60:
            raise ValueError('Expected reviewed cleaned 60-demo RGB source')
        excluded = {(e['collection'], Path(e['raw_recording']).name)
                    for e in manifest['episodes'] if not e.get('include', True)}
        if excluded != {('v1', 'demo_23'), ('v2', 'demo_6')}:
            raise ValueError('Unexpected exclusions')
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=output.name+'.', suffix='.partial', dir=output.parent)
    os.close(fd)
    report = dict(episodes=0, frames=0, invalid_pixels=0, pixels=0, clipped_pixels=0,
                  raw_valid_min=None, raw_valid_max=None, depth_spec=spec,
                  original_holes_filled=0, remaining_holes_set_to_one=0)
    try:
        shutil.copyfile(source, temporary)
        with h5py.File(temporary, 'r+') as f:
            f.attrs['rgbd_depth_spec'] = json.dumps(spec, sort_keys=True)
            f.attrs['rgb_source_sha256'] = source_hash
            for i, entry in enumerate(entries):
                ep = f[f'data/demo_{i}']; n = len(ep['actions']); directory = Path(entry['raw_recording'])
                if n != entry['stop_exclusive'] or ep.attrs['source_demo'] != entry['source_demo']:
                    raise ValueError('Cleaned episode mapping changed')
                metadata, rows = load_recording(directory)
                if len(rows) != entry['n']:
                    raise ValueError('Raw length differs from cleaning manifest')
                np.testing.assert_array_equal(ep['timestamps'][:], [r['timestamp'] for r in rows[:n]])
                ds = [ep['obs'].create_dataset(key, shape=(n,224,224,1), dtype=dtype,
                      chunks=(1,224,224,1), compression='lzf')
                      for key, dtype in zip(depth_keys, (np.float32,) if filled_mode else (np.float32, np.uint8))]
                for t, row in enumerate(rows[:n]):
                    # Confirm both RGB streams against the SAME recorded row used for depth.
                    for key, camera in (('head_rgb','head_rgb'), ('right_wrist_rgb','wrist_rgb')):
                        with np.load(directory/row['obs'][camera], allow_pickle=False) as z:
                            rgb = z['frame']
                        if ep['obs'][key].attrs.get('source_color_order', f['data'].attrs['source_color_order']) == 'bgr':
                            rgb = rgb[..., ::-1]
                        np.testing.assert_array_equal(ep['obs'][key][t], rgb)
                    path = (directory/row['obs']['wrist_depth']).resolve()
                    if not path.is_relative_to(directory.resolve()):
                        raise ValueError('Depth path escapes recording')
                    with np.load(path, allow_pickle=False) as z:
                        raw = z['frame']
                    depth, valid = preprocess_depth(raw)
                    if filled_mode:
                        depth, remaining = preprocess_depth_left_fill(raw)
                        report['remaining_holes_set_to_one'] += int(remaining.sum())
                        report['original_holes_filled'] += int((valid == 0).sum() - remaining.sum())
                        ds[0][t] = depth
                    else:
                        ds[0][t], ds[1][t] = depth, valid
                    # Read back every frame, including the mask, rather than trusting writes.
                    np.testing.assert_array_equal(ds[0][t], depth)
                    if not filled_mode:
                        np.testing.assert_array_equal(ds[1][t], valid)
                    elif not (np.isfinite(depth).all() and (depth > 0).all() and (depth <= 1).all()):
                        raise ValueError('Filled depth must be finite and in (0,1]')
                    report['pixels'] += raw.size
                    report['invalid_pixels'] += int((valid == 0).sum())
                    report['clipped_pixels'] += int((np.isfinite(raw) & (raw > 1)).sum())
                    values = raw[valid.astype(bool)]
                    if values.size:
                        lo, hi = float(values.min()), float(values.max())
                        report['raw_valid_min'] = min(lo, report['raw_valid_min'] if report['raw_valid_min'] is not None else lo)
                        report['raw_valid_max'] = max(hi, report['raw_valid_max'] if report['raw_valid_max'] is not None else hi)
                for d in ds:
                    d.attrs['preprocessing'] = json.dumps(spec, sort_keys=True)
                report['episodes'] += 1; report['frames'] += n
                print(f'{entry["collection"]}/{directory.name}: {n} aligned RGB-D frames', flush=True)
            for split in ('train','valid'):
                names = split_names(f, split)
                report[split] = dict(demos=len(names), windows=sum(len(f['data'][name]['actions']) for name in names))
        # Every pre-existing observation, label and split must be byte-for-byte identical.
        with h5py.File(source,'r') as original, h5py.File(temporary,'r') as result:
            for split in ('train','valid'):
                np.testing.assert_array_equal(original['mask/'+split], result['mask/'+split])
            for name, ep in original['data'].items():
                target = result['data'][name]
                for key in list(OBS_KEYS):
                    for start in range(0,len(ep['actions']),64):
                        np.testing.assert_array_equal(ep['obs/'+key][start:start+64],target['obs/'+key][start:start+64])
                for key in ('actions','actions_eef_cmd','actions_gripper','timestamps','dones','rewards'):
                    np.testing.assert_array_equal(ep[key][:],target[key][:])
        if sha256(source) != source_hash:
            raise ValueError('Source changed during conversion')
        os.link(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    report.update(path=str(output), bytes=output.stat().st_size, sha256=sha256(output),
                  source_sha256=source_hash, invalid_percent=100*report['invalid_pixels']/report['pixels'],
                  verification='All retained raw RGB/depth rows and timestamps checked; existing observations/actions/splits identical')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--depth-mode', choices=('raw-mask','left-fill'), default='raw-mask')
    args = parser.parse_args()
    report = prepare(args.source,args.output,args.depth_mode)
    with args.output.with_suffix('.sha256').open('x') as stream:
        stream.write(f'{report["sha256"]}  {args.output.name}\n')
    with args.output.with_suffix('.verification.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
