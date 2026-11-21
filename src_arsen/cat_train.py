"""Complementary CatBoost model; raw numeric/row geometry and optional priors."""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,Pool
from sklearn.metrics import roc_auc_score,log_loss

def run(a):
    root=Path(a.features);out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    sch=json.loads((root/'schema.json').read_text());names=sch['names']
    chosen=sch['base'] if a.block=='base' else names
    # Float category codes are stable pre-cutoff vocabularies; use native cats.
    cats=[c for c in chosen if c in sch['categories']]
    idx=[names.index(c) for c in chosen]
    meta=pd.read_parquet(root/'train_meta.parquet');v=(meta.feature1>=sch['cutoff']).to_numpy();y=meta.watched.to_numpy()
    X=pd.DataFrame(np.load(root/'train.npy',mmap_mode='r')[:,idx],columns=chosen)
    for c in cats:X[c]=X[c].fillna(-1).astype(np.int32).astype(str)
    if a.ids:
        for c in (['feature5','feature18','feature23'] if a.user else ['feature18','feature23']):
            X[c]=meta[c].fillna('__MISSING__');cats.append(c)
    if a.te:X=pd.concat([X,pd.read_parquet(root/('te_full.parquet' if a.full else 'te_valid.parquet'))],axis=1)
    params=dict(iterations=a.rounds,depth=a.depth,learning_rate=a.lr,loss_function='Logloss',eval_metric='AUC',
                task_type='GPU',devices='0',thread_count=4,random_seed=a.seed,l2_leaf_reg=10,
                border_count=128,boosting_type='Plain',bootstrap_type='Bernoulli',subsample=.8,
                one_hot_max_size=20,max_ctr_complexity=1,verbose=100,allow_writing_files=False)
    if a.full:
        conf=json.loads((out/f'{a.name}_validation.json').read_text());params['iterations']=conf['best_rounds']
        model=CatBoostClassifier(**params);model.fit(Pool(X,y,cat_features=cats));del X;gc.collect()
        model.save_model(str(out/f'{a.name}_full.cbm'))
        Xt=pd.DataFrame(np.load(root/'test.npy',mmap_mode='r')[:,idx],columns=chosen)
        for c in [c for c in chosen if c in sch['categories']]:Xt[c]=Xt[c].fillna(-1).astype(np.int32).astype(str)
        if a.ids:
            mt=pd.read_parquet(root/'test_meta.parquet')
            for c in (['feature5','feature18','feature23'] if a.user else ['feature18','feature23']):Xt[c]=mt[c].fillna('__MISSING__')
        if a.te:Xt=pd.concat([Xt,pd.read_parquet(root/'te_test.parquet')],axis=1)
        pr=model.predict_proba(Pool(Xt,cat_features=cats))[:,1]
        check=model.predict_proba(Pool(Xt.iloc[:100].iloc[::-1],cat_features=cats))[:,1]
        np.testing.assert_allclose(check,pr[:100][::-1],rtol=1e-6)
        np.save(out/f'{a.name}_test.npy',pr)
        ids=pd.read_parquet(root/'test_meta.parquet',columns=['id']).id.to_numpy()
        pd.DataFrame({'id':ids,'watched':pr}).to_csv(Path(a.subs)/f'{a.name}.csv',index=False)
    else:
        model=CatBoostClassifier(**params)
        model.fit(Pool(X.loc[~v],y[~v],cat_features=cats),eval_set=Pool(X.loc[v],y[v],cat_features=cats),early_stopping_rounds=150)
        pr=model.predict_proba(Pool(X.loc[v],cat_features=cats))[:,1]
        metrics={'auc':roc_auc_score(y[v],pr),'logloss':log_loss(y[v],pr),'best_rounds':model.get_best_iteration()+1,'params':params,'block':a.block,'te':a.te,'ids':a.ids}
        print(json.dumps(metrics,indent=2),flush=True);(out/f'{a.name}_validation.json').write_text(json.dumps(metrics,indent=2))
        model.save_model(str(out/f'{a.name}_valid.cbm'));np.save(out/f'{a.name}_valid.npy',pr)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',default='features');p.add_argument('--out',default='artifacts');p.add_argument('--subs',default='submissions');p.add_argument('--name',default='cat_base')
    p.add_argument('--block',choices=['base','all'],default='base');p.add_argument('--full',action='store_true');p.add_argument('--ids',action='store_true');p.add_argument('--user',action='store_true');p.add_argument('--te',action='store_true');p.add_argument('--rounds',type=int,default=2000);p.add_argument('--depth',type=int,default=7);p.add_argument('--lr',type=float,default=.05);p.add_argument('--seed',type=int,default=42);run(p.parse_args())
