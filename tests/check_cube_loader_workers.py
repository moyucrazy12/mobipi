"""Read-only real-data loader check; no policy, optimizer or training invocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Dataset
from robomimic.config import config_factory
from robomimic.scripts.train import make_data_loader
from rby1_mobipi.policies.cube_in_cup_experiments import load_training_data, sha256


def digest(item):
    h = hashlib.sha256()
    def array(value):
        return value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else np.asarray(value)
    h.update(np.ascontiguousarray(array(item['actions'])).tobytes())
    for key in sorted(item['obs']):
        h.update(key.encode())
        h.update(np.ascontiguousarray(array(item['obs'][key])[:2]).tobytes())
    return h.hexdigest()


class ReaderProbe(Dataset):
    def __init__(self,dataset):
        self.dataset = dataset
        self.indices = np.linspace(0,len(dataset)-1,64,dtype=int).tolist()

    def __len__(self): return len(self.indices)
    def get_dataset_sampler(self): return None

    def __getitem__(self,index):
        if not hasattr(self,'initial_handle_was_closed'):
            self.initial_handle_was_closed = self.dataset._hdf5_file is None
        item = self.dataset[self.indices[index]]
        item.update(probe_index=index,reader_pid=os.getpid(),handle_pid=self.dataset._hdf5_file_pid,
                    read_only=self.dataset.hdf5_file.mode=='r',
                    initial_handle_was_closed=self.initial_handle_was_closed)
        return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(1)
    raw=json.loads(Path(args.config).read_text());cfg=config_factory('diffusion_policy',dic=raw)
    train,valid=load_training_data(cfg)
    stats=train.get_action_normalization_stats();valid.set_action_normalization_stats(stats)
    result=dict(training_started=False,model_created=False,optimizer_created=False,
                train_windows=len(train),valid_windows=len(valid),loaders={})
    for name,ds in [('train',train),('valid',valid)]:
        probe=ReaderProbe(ds)
        expected={i:digest(ds[index]) for i,index in enumerate(probe.indices)}
        loader=make_data_loader(cfg,probe,validation=(name=='valid'))
        assert loader.num_workers==8 and loader.pin_memory and loader.persistent_workers
        assert loader.prefetch_factor==2 and loader.multiprocessing_context.get_start_method()=='spawn'
        assert ds._hdf5_file is None
        epochs=[]
        try:
            for epoch in range(2):
                pids=set();seen=set();pinned=True
                for batch in loader:
                    assert batch['actions'].shape==(8,16,10)
                    assert torch.isfinite(batch['actions']).all() and abs(batch['actions']).max()<=1
                    assert (batch['reader_pid']==batch['handle_pid']).all()
                    assert batch['read_only'].all() and batch['initial_handle_was_closed'].all()
                    pids.update(batch['reader_pid'].tolist())
                    pinned = pinned and batch['actions'].is_pinned()
                    for row,i in enumerate(batch['probe_index'].tolist()):
                        item=dict(actions=batch['actions'][row],obs={k:v[row] for k,v in batch['obs'].items()})
                        assert digest(item)==expected[i]
                        seen.add(i)
                assert seen==set(range(64)) and len(pids)==8 and os.getpid() not in pids
                if epochs:assert sorted(pids)==epochs[0]['worker_pids']
                epochs.append(dict(worker_pids=sorted(pids),samples=64,pinned_batches=pinned))
        finally:
            if loader._iterator is not None:loader._iterator._shutdown_workers()
        result['loaders'][name]=dict(num_workers=loader.num_workers,pin_memory=loader.pin_memory,
            persistent_workers=loader.persistent_workers,prefetch_factor=loader.prefetch_factor,
            multiprocessing_context='spawn',epochs=epochs,identical_to_single_process=True,
            process_local_read_only_handles=True)
    path=cfg.train.data[0]['path'];result['dataset_sha256']=sha256(path)
    assert result['dataset_sha256']==cfg.experiment.env_meta_update_dict.cube_dataset_sha256
    result['cuda_available_for_host_pinning']=torch.cuda.is_available()
    with output.open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
