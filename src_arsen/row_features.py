"""MIT-licensed row-wise feature extraction. No request-derived features.

python row_features.py --data /task/data --out features
All learned categorical vocabularies are fitted before the validation cutoff.
"""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CUTOFF = '2026-10-27 18:00:00'
EMB = [f'feature{i}' for i in list(range(26,33))+list(range(40,47))]
CAT = [f'feature{i}' for i in range(6,26) if i not in [15,18,23,24]]
HIGH = ['feature5','feature18','feature23','feature24']

def matrix(col):
    out = np.full((len(col),32), np.nan, np.float32)
    offset = 0
    for ch in col.chunks:
        valid = ~ch.is_null().to_numpy(zero_copy_only=False)
        vals = ch.flatten().to_numpy(zero_copy_only=False)
        assert len(vals) == valid.sum()*32
        out[np.flatnonzero(valid)+offset] = vals.reshape(-1,32)
        offset += len(ch)
    return out

def transform(t, numeric, maps):
    """Output for any row is invariant to other rows and batch order."""
    vals = {c:t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in numeric}
    for c in CAT:
        vals[c] = t[c].to_pandas().map(maps[c]).to_numpy(np.float32)
    M = {c:matrix(t[c]) for c in EMB}
    norms = {c:np.linalg.norm(M[c],axis=1) for c in EMB}
    for c in EMB:
        vals[f'norm_{c}'] = norms[c]
    for a in EMB[:7]:
        for b in EMB[7:]:
            d = np.sum(M[a]*M[b],axis=1)
            vals[f'dot_{a}_{b}'] = d
            vals[f'cos_{a}_{b}'] = d/(norms[a]*norms[b]+1e-6)
    base_names = list(vals)
    for a in EMB[:7]:
        for b in EMB[7:]:
            vals[f'l2_{a}_{b}'] = np.linalg.norm(M[a]-M[b],axis=1)
    for c in EMB:
        for j in range(32):
            vals[f'{c}_dim{j}'] = M[c][:,j]
    for a,b in [('feature30','feature46'),('feature32','feature43'),('feature31','feature44')]:
        for j in range(32):
            vals[f'prod_{a}_{b}_{j}'] = M[a][:,j]*M[b][:,j]
    # Row-local summaries and time. No absolute day trend extrapolation.
    time = t['feature1'].to_pandas().dt
    vals['minute'] = time.minute.to_numpy(np.float32)
    vals['hour_sin'] = np.sin(vals['feature3']*2*np.pi/24)
    vals['hour_cos'] = np.cos(vals['feature3']*2*np.pi/24)
    vals['numeric_missing'] = np.isnan(np.stack([vals[c] for c in numeric],axis=1)).sum(1)
    vals['embedding_missing'] = np.isnan(np.stack(list(norms.values()),axis=1)).sum(1)
    for a,b in [(53,54),(37,38),(55,56)]:
        x,z=vals[f'feature{a}'], vals[f'feature{b}']
        vals[f'ratio_{a}_{b}'] = x/(np.abs(z)+1)
        vals[f'diff_{a}_{b}'] = x-z
    X = np.column_stack(list(vals.values())).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, list(vals), base_names

def build(data, out):
    data,out=Path(data),Path(out); out.mkdir(parents=True,exist_ok=True)
    sch=pq.ParquetFile(data/'train.parquet').schema_arrow
    numeric=[f.name for f in sch if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)) and f.name not in ['watched','id']]
    meta=pq.read_table(data/'train.parquet',columns=['feature1','watched','request_id']+CAT+HIGH).to_pandas()
    fit=meta.feature1 < pd.Timestamp(CUTOFF)
    maps={c:{v:i for i,v in enumerate(sorted(meta.loc[fit,c].dropna().unique()))} for c in CAT}
    meta.to_parquet(out/'train_meta.parquet',index=False)
    # Verify split grouping only; request_id is never used as a model feature.
    assert not set(meta.loc[fit,'request_id']).intersection(meta.loc[~fit,'request_id'])
    del meta; gc.collect()
    for split in ['train','test']:
        pf=pq.ParquetFile(data/f'{split}.parquet')
        mm=None; pos=0
        for rb in pf.iter_batches(batch_size=65536,columns=numeric+CAT+EMB+['feature1']):
            t=pa.Table.from_batches([rb]); X,names,base=transform(t,numeric,maps)
            if mm is None:
                mm=np.lib.format.open_memmap(out/f'{split}.npy',mode='w+',dtype='float32',shape=(pf.metadata.num_rows,X.shape[1]))
                # Direct batch-invariance check of row features.
                one,_,_=transform(t.slice(17,1),numeric,maps)
                np.testing.assert_allclose(one[0],X[17],equal_nan=True,rtol=1e-5)
            mm[pos:pos+len(X)]=X; pos+=len(X)
            print(split,pos,X.shape[1],flush=True)
        mm.flush(); del mm
        if split=='test':
            pq.read_table(data/'test.parquet',columns=['id','feature1']+CAT+HIGH).to_pandas().to_parquet(out/'test_meta.parquet',index=False)
    (out/'schema.json').write_text(json.dumps({'names':names,'base':base,'numeric':numeric,'categories':CAT,'maps':maps,'cutoff':CUTOFF},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='/task/data');p.add_argument('--out',default='features');a=p.parse_args();build(a.data,a.out)
