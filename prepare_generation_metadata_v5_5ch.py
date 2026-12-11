"""Create V5 inference metadata from P1-P6 TRAIN data only."""
from pathlib import Path
import argparse
import numpy as np
CHANNELS = ['PPG_GRN','PPG_IR','PPG_RED','T1','THERM']

def build(train='train_170s_1hz_5ch.npz', output='generation_metadata_v5_5ch.npz'):
    with np.load(train, allow_pickle=False) as f:
        x = np.asarray(f['X_scaled'],dtype=np.float32)
        y = np.asarray(f['y'],dtype=np.int64)
        names = list(f['channel_names'].astype(str))
        participants = set(f['participant_id'].astype(str)) if 'participant_id' in f else None
    if x.ndim != 3 or x.shape[1:] != (170,5) or y.shape != (len(x),) or names != CHANNELS:
        raise ValueError('Unexpected training data dimensions/channels')
    if participants is not None and participants != {f'P{i}' for i in range(1,7)}:
        raise ValueError(f'Expected P1-P6 train only, got {participants}')
    if not np.isfinite(x).all() or set(np.unique(y)) != {0,1}:
        raise ValueError('Invalid values or class labels')
    t = np.linspace(-1.,1.,170,dtype=np.float32)
    baseline = x.mean(axis=1,keepdims=True)
    centered = x-baseline
    slopes = (np.einsum('t,ntc->nc',t,centered)/float(np.sum(t**2))).astype(np.float32)
    residuals = centered - slopes[:,None,:]*t[None,:,None]
    scales = np.maximum(residuals.reshape(-1,5).std(axis=0,ddof=0),1e-6).astype(np.float32)
    result=dict(residual_scales=scales,centered_time=t,slope_pool_rest=slopes[y==0],
                slope_pool_stress=slopes[y==1],channel_names=np.asarray(CHANNELS),
                sampling_rate_hz=np.float32(1.),sequence_length=np.int64(170),
                source_split=np.asarray('P1-P6 train only'),model_version=np.asarray('v5_5ch_corr2'))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,**result)
    print(f'Saved {output}: rest={len(result["slope_pool_rest"])}, stress={len(result["slope_pool_stress"])}; scales={scales}')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',default='train_170s_1hz_5ch.npz');p.add_argument('--output',default='generation_metadata_v5_5ch.npz');a=p.parse_args();build(a.train,a.output)
