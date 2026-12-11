"""Generate 170x5 scaled physiological windows using frozen V5 five-channel epoch-10 model.

Requires hybrid_decomposed_cgan_v5_port_170s_5ch.py, checkpoint_epoch_010.pt,
and generation_metadata_v5_5ch.npz in the working directory.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from hybrid_decomposed_cgan_v5_port_170s_5ch import (
    ConditionalBaselineGenerator, ConditionalResidualGenerator,
    remove_residual_mean_and_slope, reconstruct_hybrid_window,
)
CHANNELS = ['PPG_GRN','PPG_IR','PPG_RED','T1','THERM']
EXPECTED_RUN = 'hybrid_decomposed_cgan_v5_port_170s_5ch_corr2_100_epochs'

def generate(checkpoint='checkpoint_epoch_010.pt',metadata='generation_metadata_v5_5ch.npz',
             n_rest=100,n_stress=100,seed=20261000,batch_size=16,device='cpu'):
    if n_rest < 0 or n_stress < 0 or n_rest+n_stress < 1 or batch_size < 1:
        raise ValueError('Counts must be nonnegative with at least one sample; batch_size > 0')
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if ckpt.get('epoch') != 10 or ckpt.get('config',{}).get('run_name') != EXPECTED_RUN:
        raise ValueError('Checkpoint does not match primary V5 five-channel epoch-10 experiment')
    config=ckpt['config']
    if config['n_channels'] != 5 or config['sequence_length'] != 170 or list(config['channels']) != CHANNELS:
        raise ValueError('Unexpected checkpoint configuration')
    with np.load(metadata,allow_pickle=False) as f:
        names=list(f['channel_names'].astype(str));t=np.asarray(f['centered_time'],dtype=np.float32)
        scales=np.asarray(f['residual_scales'],dtype=np.float32)
        pools=[np.asarray(f['slope_pool_rest'],dtype=np.float32),np.asarray(f['slope_pool_stress'],dtype=np.float32)]
        fs=float(f['sampling_rate_hz'])
    if names != CHANNELS or t.shape != (170,) or not np.allclose(t,np.linspace(-1,1,170)) or scales.shape != (5,) or any(p.ndim!=2 or p.shape[1]!=5 or not len(p) for p in pools):
        raise ValueError('Metadata is not from matching V5 five-channel decomposition')
    if not np.isfinite(scales).all() or np.any(scales <= 0) or any(not np.isfinite(p).all() for p in pools):
        raise ValueError('Invalid metadata values')
    global_dim=32;sequence_dim=16
    base=ConditionalBaselineGenerator(noise_dim=global_dim,n_channels=5,hidden_dim=128).to(device)
    residual=ConditionalResidualGenerator(sequence_noise_dim=sequence_dim,global_noise_dim=global_dim,
        n_channels=5,sequence_length=170,hidden_dim=96,
        n_layers=2,initial_residual_gains=[3.,2.,1.7,4.,3.]).to(device)
    base.load_state_dict(ckpt['baseline_generator_state_dict'],strict=True)
    residual.load_state_dict(ckpt['residual_generator_state_dict'],strict=True)
    base.eval();residual.eval()
    labels=np.asarray([0]*n_rest+[1]*n_stress,dtype=np.int64)
    rng=np.random.default_rng(seed+1)  # matches independent slope RNG in final evaluation
    slopes=np.empty((len(labels),5),dtype=np.float32)
    for c,pool in enumerate(pools):
        ix=np.flatnonzero(labels==c)
        if len(ix):slopes[ix]=pool[rng.integers(0,len(pool),size=len(ix))]
    torch_rng=torch.Generator(device='cpu').manual_seed(seed)
    # Draw all noise up front, so results are independent of batch size on CPU.
    zg=torch.randn(len(labels),global_dim,generator=torch_rng)
    zs=torch.randn(len(labels),170,sequence_dim,generator=torch_rng)
    tt=torch.from_numpy(t).to(device);ss=torch.from_numpy(scales).to(device)
    outputs=[]
    with torch.inference_mode():
        for i in range(0,len(labels),batch_size):
            j=min(i+batch_size,len(labels));y=torch.as_tensor(labels[i:j],device=device)
            g=zg[i:j].to(device);s=zs[i:j].to(device)
            b=base(g,y)
            r=remove_residual_mean_and_slope(residual(s,g,y),tt)
            x=reconstruct_hybrid_window(baselines=b,sampled_slopes=torch.from_numpy(slopes[i:j]).to(device),
                normalized_residuals=r,residual_scales=ss,centered_time=tt)
            outputs.append(x.cpu().numpy())
    x=np.concatenate(outputs).astype(np.float32)
    if x.shape!=(len(labels),170,5) or not np.isfinite(x).all():raise RuntimeError('Invalid generated output')
    return dict(X_scaled=x,y=labels,channel_names=np.asarray(names),sampling_rate_hz=np.float32(fs),
                seed=np.int64(seed),epoch=np.int64(10),run_name=np.asarray(EXPECTED_RUN))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='checkpoint_epoch_010.pt');p.add_argument('--metadata',default='generation_metadata_v5_5ch.npz')
    p.add_argument('--n-rest',type=int,default=100);p.add_argument('--n-stress',type=int,default=100)
    p.add_argument('--seed',type=int,default=20261000);p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--device',default='cpu');p.add_argument('--output',default='synthetic_v5_5ch.npz')
    a=p.parse_args();out=generate(a.checkpoint,a.metadata,a.n_rest,a.n_stress,a.seed,a.batch_size,a.device)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**out)
    print(f'Saved {path}: X_scaled={out["X_scaled"].shape}, y={out["y"].shape} (model-scaled units)')
if __name__=='__main__':main()
