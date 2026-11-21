"""Allowed train-only priors, outer time holdout, user-grouped inner OOF.

No validation/test label is read when fitting that partition's statistics.
No request features. All inference maps are frozen from train.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

COLS=['feature18','feature23','feature20','feature9','feature12','feature19']

def keys(meta):
    x=meta[COLS].fillna('__MISSING__').copy()
    x['post_lang']=meta.feature18.fillna('')+'_'+meta.feature6.fillna('')
    x['author_lang']=meta.feature23.fillna('')+'_'+meta.feature6.fillna('')
    return x

def fit_maps(k,y):
    prior=float(np.mean(y));maps={}
    for c in k:
        stats=pd.DataFrame({'key':k[c].to_numpy(),'y':y}).groupby('key').y.agg(['sum','count'])
        maps[c]=stats
    return prior,maps

def apply_maps(k,prior,maps):
    cols={}
    for c,stats in maps.items():
        counts=k[c].map(stats['count']).fillna(0).to_numpy(np.float32)
        sums=k[c].map(stats['sum']).fillna(0).to_numpy(np.float32)
        for smooth in [20,100]:
            cols[f'te_{c}_{smooth}']=(sums+smooth*prior)/(counts+smooth)
        cols[f'count_{c}']=np.log1p(counts)
    return pd.DataFrame(cols)

def oof_and_eval(meta,eval_meta,save):
    k=keys(meta);y=meta.watched.to_numpy();cols=None;values=None
    for fold,(it,iv) in enumerate(GroupKFold(5).split(k,y,meta.feature5)):
        p,m=fit_maps(k.iloc[it],y[it]);z=apply_maps(k.iloc[iv],p,m)
        if values is None:values=np.empty((len(k),z.shape[1]),np.float32);cols=list(z)
        values[iv]=z.values
        print('prior fold',fold,flush=True)
    p,m=fit_maps(k,y)
    # Saved maps are private competition-derived artifacts, not for redistribution.
    save.mkdir(exist_ok=True,parents=True)
    for c,s in m.items():s.to_parquet(save/f'{c}.parquet')
    (save/'prior.json').write_text(json.dumps({'prior':p,'columns':cols}))
    return pd.DataFrame(values,columns=cols),apply_maps(keys(eval_meta),p,m)

def main():
    p=argparse.ArgumentParser();p.add_argument('--features',default='features');a=p.parse_args();root=Path(a.features)
    tr=pd.read_parquet(root/'train_meta.parquet');te=pd.read_parquet(root/'test_meta.parquet')
    cutoff=json.loads((root/'schema.json').read_text())['cutoff'];v=(tr.feature1>=cutoff).to_numpy()
    fit,val=oof_and_eval(tr.loc[~v],tr.loc[v],root/'maps_valid')
    allval=pd.DataFrame(np.empty((len(tr),fit.shape[1]),np.float32),columns=fit.columns)
    allval.loc[~v]=fit.values;allval.loc[v]=val.values;allval.to_parquet(root/'te_valid.parquet',index=False)
    full,test=oof_and_eval(tr,te,root/'maps_full')
    full.to_parquet(root/'te_full.parquet',index=False);test.to_parquet(root/'te_test.parquet',index=False)

if __name__=='__main__':main()
