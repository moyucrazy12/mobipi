"""RGB-D contract tests; optional real-data one-update/checkpoint integration test."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from rby1_mobipi.policies.cube_depth import DEPTH_KEYS, preprocess_depth
from rby1_mobipi.policies.cube_in_cup_experiments import configuration, load_training_data, validate

PROFILE = 'relative_10d_cleaned60_rgbd_e50'


class DepthTests(unittest.TestCase):
    def test_fixed_clip_and_validity(self):
        raw = np.full((224,224,1), .25, np.float32)
        raw[0,:7,0] = [0,np.nan,np.inf,-np.inf,-1,.5,2]
        original = raw.copy()
        depth, mask = preprocess_depth(raw)
        np.testing.assert_array_equal(depth[0,:7,0],[0,0,0,0,0,.5,1])
        np.testing.assert_array_equal(mask[0,:7,0],[0,0,0,0,0,1,1])
        np.testing.assert_array_equal(raw,original)
        self.assertEqual(depth.dtype,np.float32); self.assertEqual(mask.dtype,np.uint8)
        other = raw.copy(); other[-1,-1,0] = 100
        self.assertEqual(preprocess_depth(other)[0][100,100,0],.25)
        with self.assertRaises(ValueError): preprocess_depth(raw[...,0])

    def test_profile_and_rgb_compatibility(self):
        rgb = configuration('relative_10d_cleaned60_e50','/tmp/data','/tmp/out')
        cfg = configuration(PROFILE,'/tmp/data','/tmp/out')
        self.assertFalse(rgb.observation.modalities.obs.depth)
        self.assertEqual(list(cfg.observation.modalities.obs.depth),list(DEPTH_KEYS))
        self.assertEqual(cfg.train.num_epochs,50)
        self.assertEqual(cfg.train.batch_size,8)
        self.assertEqual(cfg.train.num_data_workers,8)
        self.assertEqual(cfg.train.num_validation_data_workers,8)
        self.assertTrue(cfg.train.pin_memory and cfg.train.persistent_workers)
        self.assertEqual(cfg.train.prefetch_factor,2)
        self.assertEqual(cfg.algo,rgb.algo)
        self.assertEqual(cfg.observation.encoder.depth,cfg.observation.encoder.rgb)
        self.assertEqual(cfg.experiment.save.every_n_epochs,5)
        self.assertTrue(cfg.experiment.validate)
        from rby1_mobipi.policies.cube_in_cup_experiments import main
        with patch('sys.argv',['cube','train','--experiment',PROFILE,'--dataset','/tmp/data',
                              '--output','/tmp/new-output','--device','cuda']), \
             patch('rby1_mobipi.policies.cube_in_cup_experiments.train',return_value=None) as launch:
            main()
            self.assertEqual(launch.call_args.kwargs['experiment'],PROFILE)
            self.assertEqual(launch.call_args.kwargs['device'],'cuda')

    @unittest.skipUnless(os.environ.get('CUBE_RGBD_DATASET'),'Set CUBE_RGBD_DATASET for full-data integration')
    def test_real_dataset_optimizer_and_checkpoint(self):
        import torch
        from torch.utils.data import DataLoader
        from robomimic.algo import algo_factory
        from robomimic.utils import file_utils, train_utils, obs_utils
        from robomimic.utils.rby1_relative_cartesian import encode_relative_target, pose9_to_transform
        from rby1_mobipi.policies.cube_actions import measured_poses
        torch.set_num_threads(2); torch.manual_seed(2026)
        profile = os.environ.get('CUBE_DEPTH_PROFILE', PROFILE)
        depth_keys = tuple(configuration(profile,'/tmp/data','/tmp/out').observation.modalities.obs.depth)
        path = Path(os.environ['CUBE_RGBD_DATASET']).resolve()
        report = validate(profile,path)
        self.assertEqual(report['splits']['train'],dict(demos=53,windows=24696))
        self.assertEqual(report['splits']['valid'],dict(demos=7,windows=3089))
        with tempfile.TemporaryDirectory() as temp:
            cfg = configuration(profile,path,temp)
            obs_utils.initialize_obs_utils_with_config(cfg)
            meta = file_utils.get_shape_metadata_from_dataset(str(path),cfg.train.action_keys,cfg.all_obs_keys)
            self.assertEqual(meta['ac_dim'],10)
            for key in depth_keys: self.assertEqual(tuple(meta['all_shapes'][key]),(1,224,224))
            train, valid = load_training_data(cfg)
            try:
                self.assertEqual(len(train),24696); self.assertEqual(len(valid),3089)
                stats = train.get_action_normalization_stats(); valid.set_action_normalization_stats(stats)
                actual_scale = np.concatenate([stats[k]['scale'] for k in cfg.train.action_keys],axis=-1)
                actual_offset = np.concatenate([stats[k]['offset'] for k in cfg.train.action_keys],axis=-1)
                # Independently fit extrema over ALL cleaned training windows only.
                lo = np.full(10,np.inf); hi = -lo
                with h5py.File(path,'r') as f:
                    for dataset in (train,valid):
                        for name in dataset.demos:
                            ep = f['data/'+name]; n = len(ep['actions']); poses = measured_poses(ep['obs'])
                            indices = np.clip(np.arange(n)[:,None]+np.arange(-1,15),0,n-1)
                            rel = encode_relative_target(poses[:,None],pose9_to_transform(ep['actions_eef_cmd'][:])[indices]).astype(np.float32)
                            actions = np.concatenate((rel,ep['actions_gripper'][:][indices]),axis=-1)
                            if dataset is train:
                                lo = np.minimum(lo,actions.min(axis=(0,1))); hi = np.maximum(hi,actions.max(axis=(0,1)))
                            depth_arrays = {key: ep['obs/'+key][:] for key in depth_keys}
                            for t in (0,n//2,n-1):
                                sample = dataset[dataset._demo_id_to_start_indices[name]+t]
                                physical = sample['actions']*actual_scale+actual_offset
                                np.testing.assert_allclose(physical,actions[t],atol=2e-6)
                                for key in depth_keys:
                                    expected = depth_arrays[key][indices[t]]
                                    np.testing.assert_array_equal(sample['obs'][key],expected)
                    span = hi-lo; scale = span/(2*.999999); scale[span<1e-4] = 1
                    offset = lo+scale*.999999; offset[span<1e-4] = lo[span<1e-4]
                    np.testing.assert_allclose(actual_scale,scale[None],rtol=2e-6,atol=1e-7)
                    np.testing.assert_allclose(actual_offset,offset[None],rtol=2e-6,atol=1e-7)
                print('PASS: all dataset shapes, cleaned boundaries, splits, padded labels and training-only normalization',flush=True)
                model = algo_factory(cfg.algo_name,cfg,meta['all_shapes'],meta['ac_dim'],torch.device('cpu'))
                model.set_train()
                batch = next(iter(DataLoader(train,batch_size=1,num_workers=0)))
                batch = model.postprocess_batch_for_training(model.process_batch_for_training(batch),None)
                for key in depth_keys: self.assertEqual(tuple(batch['obs'][key].shape),(1,2,1,224,224))
                # Every configured depth encoder must receive gradients and update parameters.
                convs = [(name,m) for name,m in model.nets.named_modules()
                         if isinstance(m,torch.nn.Conv2d) and m.in_channels==1]
                self.assertEqual(len(convs),len(depth_keys))
                before = [m.weight.detach().clone() for _,m in convs]
                info = model.train_on_batch(batch,epoch=1)
                self.assertTrue(torch.isfinite(info['losses']['l2_loss']))
                for old,(_,m) in zip(before,convs):
                    self.assertIsNotNone(m.weight.grad)
                    self.assertGreater(float(m.weight.grad.abs().sum()),0)
                    self.assertFalse(torch.equal(old,m.weight))
                model.set_eval()
                ckpt = Path(temp)/'smoke.pth'
                train_utils.save_model(model,cfg,{},meta,str(ckpt),action_normalization_stats=stats)
                # Explicit trusted local checkpoint; compatible with PyTorch 2.6+ defaults.
                restored, saved = file_utils.policy_from_checkpoint(device=torch.device('cpu'),
                    ckpt_dict=torch.load(ckpt,map_location='cpu',weights_only=False))
                for name,value in model.nets.state_dict().items():
                    torch.testing.assert_close(value,restored.policy.nets.state_dict()[name],rtol=0,atol=0)
                for name,value in model.ema.averaged_model.state_dict().items():
                    torch.testing.assert_close(value,restored.policy.ema.averaged_model.state_dict()[name],rtol=0,atol=0)
                # Native training checks action bounds on its first TRAINING batch.
                restored.policy.process_batch_for_training(next(iter(DataLoader(train,batch_size=1,num_workers=0))))
                val = next(iter(DataLoader(valid,batch_size=1,num_workers=0)))
                val = restored.policy.postprocess_batch_for_training(restored.policy.process_batch_for_training(val),None)
                v = restored.policy.train_on_batch(val,epoch=1,validate=True)
                self.assertTrue(torch.isfinite(v['losses']['l2_loss']))
                report.update(train_loss=float(info['losses']['l2_loss']),valid_loss=float(v['losses']['l2_loss']),
                    optimizer_steps=1,device='cpu',depth_encoder_gradients=True,mask_encoder_gradients='right_wrist_depth_valid' in depth_keys,profile=profile,observation_keys=list(meta['all_shapes']),
                    normalization=dict(scale=scale.tolist(),offset=offset.tolist()),checkpoint_roundtrip=True)
                if os.environ.get('CUBE_RGBD_REPORT'):
                    Path(os.environ['CUBE_RGBD_REPORT']).write_text(json.dumps(report,indent=2)+'\n')
            finally:
                train.close_and_delete_hdf5_handle(); valid.close_and_delete_hdf5_handle()


if __name__ == '__main__': unittest.main()
