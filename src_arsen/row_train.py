"""GPU XGBoost temporal validation and exact-round full refit."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score,log_loss

def run(a):
    root=Path(a.features); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    schema=json.loads((root/'schema.json').read_text()); names=schema['names']
    meta=pd.read_parquet(root/'train_meta.parquet',columns=['watched','feature1'])
    y=meta.watched.to_numpy();v=(meta.feature1>=schema['cutoff']).to_numpy()
    selected=schema['base'] if a.block=='base' else names
    idx=[names.index(c) for c in selected]
    X=np.load(root/'train.npy',mmap_mode='r')[:,idx].copy(order='C')
    if a.te:
        te=pd.read_parquet(root/('te_full.parquet' if a.full else 'te_valid.parquet'))
        X=np.column_stack([X,te.values]);selected+=list(te.columns)
    types=['c' if c in schema['categories'] else 'q' for c in selected]
    params=dict(objective='binary:logistic',eval_metric='auc',tree_method='hist',device=a.device,
                learning_rate=a.lr,max_depth=a.depth,subsample=.85,colsample_bytree=.7,
                min_child_weight=10,reg_lambda=10,max_bin=256,seed=a.seed,nthread=4,max_cat_to_onehot=16)
    if a.full:
        config=json.loads((out/f'{a.name}_validation.json').read_text())
        rounds=config['best_rounds']
        d=xgb.QuantileDMatrix(X,y,feature_names=selected,feature_types=types);del X;gc.collect()
        model=xgb.train(params,d,rounds,verbose_eval=100);del d;gc.collect()
        model.save_model(out/f'{a.name}_full.ubj')
        Xt=np.load(root/'test.npy',mmap_mode='r')[:,idx].copy(order='C')
        if a.te:
            Xt=np.column_stack([Xt,pd.read_parquet(root/'te_test.parquet').values])
        dm=xgb.DMatrix(Xt,feature_names=selected,feature_types=types)
        pr=model.predict(dm)
        # Prediction invariance across batch sizes and ordering.
        s=np.arange(0,len(Xt),max(1,len(Xt)//100))[:100][::-1]
        check=model.predict(xgb.DMatrix(Xt[s],feature_names=selected,feature_types=types))
        np.testing.assert_allclose(check,pr[s],rtol=1e-6)
        ids=pd.read_parquet(root/'test_meta.parquet',columns=['id']).id.to_numpy()
        assert len(np.unique(ids))==len(ids) and np.isfinite(pr).all() and ((pr>=0)&(pr<=1)).all()
        np.save(out/f'{a.name}_test.npy',pr)
        path=Path(a.subs)/f'{a.name}.csv';path.parent.mkdir(exist_ok=True,parents=True)
        pd.DataFrame({'id':ids,'watched':pr}).to_csv(path,index=False)
        (out/f'{a.name}_submission.json').write_text(json.dumps({'file':str(path),'rows':len(pr),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rounds':rounds,'batch_invariance':'passed'},indent=2))
        print('WRITTEN',path,len(pr),flush=True)
    else:
        d=xgb.QuantileDMatrix(X[~v],y[~v],feature_names=selected,feature_types=types)
        dv=xgb.QuantileDMatrix(X[v],y[v],ref=d,feature_names=selected,feature_types=types)
        del X;gc.collect();tic=time.time()
        model=xgb.train(params,d,a.rounds,evals=[(dv,'valid')],early_stopping_rounds=120,verbose_eval=100)
        best=model[:model.best_iteration+1];pr=best.predict(dv)
        metrics=dict(auc=roc_auc_score(y[v],pr),logloss=log_loss(y[v],pr),best_rounds=model.best_iteration+1,
                     train_rows=int((~v).sum()),valid_rows=int(v.sum()),params=params,block=a.block,te=a.te,
                     seconds=time.time()-tic,features=len(selected),cutoff=schema['cutoff'])
        print(json.dumps(metrics,indent=2),flush=True)
        (out/f'{a.name}_validation.json').write_text(json.dumps(metrics,indent=2))
        best.save_model(out/f'{a.name}_valid.ubj');np.save(out/f'{a.name}_valid.npy',pr)
        pd.Series(best.get_score(importance_type='gain')).sort_values(ascending=False).to_csv(out/f'{a.name}_importance.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',default='features');p.add_argument('--out',default='artifacts');p.add_argument('--subs',default='submissions')
    p.add_argument('--name',default='row_base');p.add_argument('--block',choices=['base','all'],default='base');p.add_argument('--te',action='store_true');p.add_argument('--full',action='store_true')
    p.add_argument('--depth',type=int,default=7);p.add_argument('--lr',type=float,default=.05);p.add_argument('--rounds',type=int,default=1800);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda');run(p.parse_args())
