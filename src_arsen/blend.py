"""Fixed probability blending, evaluation and submission validation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='row_ensemble_v1');p.add_argument('--weights',default='{"cat_priors":0.2833333333333333,"cat_rich":0.2833333333333333,"cat_deep":0.2833333333333333,"dcn1":0.15}');p.add_argument('--weights-file');p.add_argument('--data',default='/task/data');p.add_argument('--test',action='store_true');a=p.parse_args()
    w=json.loads(Path(a.weights_file).read_text() if a.weights_file else a.weights);assert abs(sum(w.values())-1)<1e-8
    sp='test' if a.test else 'valid'
    pr=sum(np.load(f'artifacts/{n}_{sp}.npy')*weight for n,weight in w.items())
    np.save(f'artifacts/{a.name}_{sp}.npy',pr)
    info={'name':a.name,'weights':w}
    if not a.test:
        meta=pd.read_parquet('features/train_meta.parquet',columns=['watched','feature1']);meta=meta.loc[meta.feature1>='2026-10-27 18:00:00'];y=meta.watched.to_numpy()
        info.update(auc=roc_auc_score(y,pr),logloss=log_loss(y,pr))
        for low,high in [('2026-10-27 18:00:00','2026-10-28 06:00:00'),('2026-10-28 06:00:00','2026-10-28 18:00:00')]:
            mask=((meta.feature1>=low)&(meta.feature1<high)).to_numpy();info[f'auc_{low}']=roc_auc_score(y[mask],pr[mask])
    else:
        ids=pd.read_parquet('features/test_meta.parquet',columns=['id']).id.to_numpy()
        assert len(pr)==len(ids) and len(np.unique(ids))==len(ids) and np.isfinite(pr).all() and (pr>=0).all() and (pr<=1).all()
        path=Path(f'submissions/{a.name}.csv');pd.DataFrame({'id':ids,'watched':pr}).to_csv(path,index=False)
        sample=pd.read_csv(Path(a.data)/'sample_submission.csv',usecols=['id']);assert np.array_equal(ids,sample.id.to_numpy())
        info.update(rows=len(pr),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    Path(f'artifacts/{a.name}_{sp}.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2),flush=True)

if __name__=='__main__':main()
