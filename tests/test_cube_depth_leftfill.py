"""Left-fill depth-only contract; no training or robot access."""
import unittest
import numpy as np
from rby1_mobipi.policies.cube_depth import preprocess_depth_left_fill, LEFT_FILL_SPEC
from rby1_mobipi.policies.cube_in_cup_experiments import configuration, contract

PROFILE='relative_10d_cleaned60_depth_leftfill_e50'

class LeftFillTests(unittest.TestCase):
    def test_left_donors_fallback_and_valid_pixel_preservation(self):
        raw=np.full((224,224,1),.3,np.float32)
        raw[0,:9,0]=[0,np.nan,.2,0,np.inf,.6,-1,2,0]
        raw[1,:,0]=0
        before=raw.copy();depth,remaining=preprocess_depth_left_fill(raw)
        np.testing.assert_array_equal(depth[0,:9,0],[1,1,np.float32(.2),np.float32(.2),np.float32(.2),np.float32(.6),np.float32(.6),1,1])
        np.testing.assert_array_equal(remaining[0,:9,0],[1,1,0,0,0,0,0,0,0])
        np.testing.assert_array_equal(depth[1,:,0],np.ones(224))
        np.testing.assert_array_equal(raw,before)
        self.assertEqual(depth.dtype,np.float32)
        self.assertTrue(np.isfinite(depth).all() and (depth>0).all() and (depth<=1).all())
        raw[100,200,0]=100
        self.assertEqual(preprocess_depth_left_fill(raw)[0][100,100,0],np.float32(.3))

    def test_profile_has_one_depth_encoder_and_unchanged_actions(self):
        new=configuration(PROFILE,'/tmp/dataset','/tmp/new-output')
        old=configuration('relative_10d_cleaned60_rgbd_e50','/tmp/dataset','/tmp/old-output')
        self.assertEqual(list(new.observation.modalities.obs.depth),['right_wrist_depth'])
        self.assertEqual(new.observation.modalities.obs.rgb,old.observation.modalities.obs.rgb)
        self.assertEqual(new.observation.modalities.obs.low_dim,old.observation.modalities.obs.low_dim)
        self.assertEqual(new.algo,old.algo)
        self.assertEqual(new.train.num_epochs,50)
        self.assertEqual(new.train.batch_size,8)
        self.assertEqual(new.train.num_data_workers,8)
        self.assertEqual(contract(PROFILE),contract('relative_10d'))
        self.assertFalse(LEFT_FILL_SPEC['validity_input'])

if __name__=='__main__':unittest.main()
