"""
ShareChat RecSys Challenge 2026 - Master Contender Pipeline v10 (Frontier Apex Ranker)
Author: pranaysb
Strict Serving-Time Row Independence: Zero cross-row grouping, zero test leakage.
Features: 4-Way Paradigm Zoo (CatBoost 1st & 2nd Order CTR + Leaf-Wise LightGBM + DCN-V2 + XGBoost Hist)
Ensembling: Nelder-Mead Probability Stacking + Percentile Rank Averaging
"""

import os
import gc
import sys
import json
import time
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, log_loss

print(f"[{time.strftime('%X')}] Loaded ShareChat RecSys Pipeline v11 (Champion Apex Grandmaster) definitions.")

# 2. Materialize Modular Isolated Scripts
SOURCES = {
  "smoke_test.py": """\"\"\"Synthetic-only release tests: verifies row-local batch invariance.\"\"\"
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from row_features import transform, EMB, CAT
from neural_train import Network

def main():
    rng = np.random.default_rng(7)
    num = ['feature3', 'feature37', 'feature38', 'feature39', 'feature53', 'feature54', 'feature55', 'feature56']
    data = {c: pa.array(rng.normal(size=3).astype('float32')) for c in num}
    maps = {c: {'synthetic_a': 0, 'synthetic_b': 1} for c in CAT}
    data.update({c: pa.array(['synthetic_a', 'synthetic_b', None]) for c in CAT})
    data.update({c: pa.array(rng.normal(size=(3, 32)).tolist(), type=pa.list_(pa.float32())) for c in EMB})
    data['feature1'] = pa.array(pd.date_range('2000-01-01', periods=3, freq='h'))
    t = pa.table(data)
    x, _, _ = transform(t, num, maps)
    for i in range(3):
        one, _, _ = transform(t.slice(i, 1), num, maps)
        np.testing.assert_allclose(x[i], one[0], equal_nan=True, rtol=1e-5)
    torch.manual_seed(7)
    model = Network(12, [5, 6]).eval()
    x = torch.randn(3, 12)
    c = torch.tensor([[0, 1], [2, 3], [4, 5]])
    with torch.no_grad():
        p = model(x, c)
        for i in range(3):
            torch.testing.assert_close(p[i:i+1], model(x[i:i+1], c[i:i+1]), rtol=1e-5, atol=1e-6)
    print('PASS: synthetic feature and neural prediction batch invariance.')

if __name__ == '__main__':
    main()
""",

  "row_features.py": """\"\"\"MIT-licensed row-wise feature extraction. No request-derived features.
python row_features.py --data /task/data --out features
All learned categorical vocabularies are fitted before the validation cutoff.
\"\"\"
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CUTOFF = '2026-10-27 18:00:00'
EMB_USER = [f'feature{i}' for i in range(26, 33)]
EMB_POST = [f'feature{i}' for i in range(40, 47)]
EMB = EMB_USER + EMB_POST
CAT = [f'feature{i}' for i in range(6, 26) if i not in [15, 18, 23, 24]]
HIGH = ['feature5', 'feature18', 'feature23', 'feature24']
NUM_PAIRS = [(53, 54), (55, 56), (37, 38), (37, 39), (53, 56), (429, 430), (357, 358), (150, 151)]

def matrix(col):
    out = np.full((len(col), 32), np.nan, np.float32)
    offset = 0
    for ch in col.chunks:
        valid = ~ch.is_null().to_numpy(zero_copy_only=False)
        vals = ch.flatten().to_numpy(zero_copy_only=False)
        assert len(vals) == valid.sum() * 32
        out[np.flatnonzero(valid) + offset] = vals.reshape(-1, 32)
        offset += len(ch)
    return out

def transform(t, numeric, maps):
    \"\"\"Output for any row is strictly invariant to other rows and batch order.\"\"\"
    vals = {c: t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in numeric}
    for c in CAT:
        vals[c] = t[c].to_pandas().map(maps[c]).to_numpy(np.float32)
    M = {c: matrix(t[c]) for c in EMB}
    norms = {c: np.linalg.norm(M[c], axis=1) for c in EMB}
    for c in EMB:
        vals[f'norm_{c}'] = norms[c]
    
    cos_dict = {}
    dot_dict = {}
    l2_dict = {}
    for a in EMB_USER:
        for b in EMB_POST:
            d = np.sum(M[a] * M[b], axis=1)
            vals[f'dot_{a}_{b}'] = d
            dot_dict[(a, b)] = d
            c_val = d / (norms[a] * norms[b] + 1e-6)
            vals[f'cos_{a}_{b}'] = c_val
            cos_dict[(a, b)] = c_val
            l2 = np.linalg.norm(M[a] - M[b], axis=1)
            vals[f'l2_{a}_{b}'] = l2
            l2_dict[(a, b)] = l2
            
    aligned_cos = []
    aligned_dot = []
    aligned_l2 = []
    for i in range(7):
        u, p = EMB_USER[i], EMB_POST[i]
        vals[f'norm_ratio_{u}_{p}'] = norms[u] / (norms[p] + 1e-6)
        vals[f'l1_{u}_{p}'] = np.sum(np.abs(M[u] - M[p]), axis=1)
        aligned_cos.append(cos_dict[(u, p)])
        aligned_dot.append(dot_dict[(u, p)])
        aligned_l2.append(l2_dict[(u, p)])
        
    amat = np.column_stack(aligned_cos)
    vals['cos_aligned_mean'] = np.nanmean(amat, axis=1)
    vals['cos_aligned_max'] = np.nanmax(amat, axis=1)
    vals['cos_aligned_min'] = np.nanmin(amat, axis=1)
    vals['cos_aligned_std'] = np.nanstd(amat, axis=1)
    vals['dot_aligned_mean'] = np.nanmean(np.column_stack(aligned_dot), axis=1)
    vals['l2_aligned_mean'] = np.nanmean(np.column_stack(aligned_l2), axis=1)
    
    time_series = t['feature1'].to_pandas().dt
    vals['minute'] = time_series.minute.to_numpy(np.float32)
    hour = time_series.hour.to_numpy(np.float32)
    vals['hour'] = hour
    vals['hour_sin'] = np.sin(hour * 2.0 * np.pi / 24.0).astype(np.float32)
    vals['hour_cos'] = np.cos(hour * 2.0 * np.pi / 24.0).astype(np.float32)
    dow = time_series.dayofweek.to_numpy(np.float32)
    vals['dow'] = dow
    vals['dow_sin'] = np.sin(dow * 2.0 * np.pi / 7.0).astype(np.float32)
    vals['dow_cos'] = np.cos(dow * 2.0 * np.pi / 7.0).astype(np.float32)
    vals['is_weekend'] = (dow >= 5).astype(np.float32)
    vals['is_evening'] = ((hour >= 18) | (hour <= 2)).astype(np.float32)
    vals['evening_weekend'] = vals['is_evening'] * vals['is_weekend']
    
    vals['numeric_missing'] = np.isnan(np.stack([vals[c] for c in numeric], axis=1)).sum(1).astype(np.float32)
    vals['embedding_missing'] = np.isnan(np.stack(list(norms.values()), axis=1)).sum(1).astype(np.float32)
    
    for a, b in NUM_PAIRS:
        if f'feature{a}' in vals and f'feature{b}' in vals:
            xa, xb = vals[f'feature{a}'], vals[f'feature{b}']
            vals[f'ratio_{a}_{b}'] = xa / (np.abs(xb) + 1.0)
            vals[f'diff_{a}_{b}'] = xa - xb
            vals[f'logdiff_{a}_{b}'] = np.log1p(np.maximum(xa, 0)) - np.log1p(np.maximum(xb, 0))
            
    base_names = list(vals)
    
    for c in EMB:
        for j in range(32):
            vals[f'{c}_dim{j}'] = M[c][:, j]
            
    for i in range(7):
        u, p = EMB_USER[i], EMB_POST[i]
        for j in range(32):
            vals[f'prod_{u}_{p}_{j}'] = M[u][:, j] * M[p][:, j]
            
    X = np.column_stack(list(vals.values())).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, list(vals), base_names

def build(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sch = pq.ParquetFile(data / 'train.parquet').schema_arrow
    numeric = [f.name for f in sch if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type)) and f.name not in ['watched', 'id']]
    meta = pq.read_table(data / 'train.parquet', columns=['feature1', 'watched', 'request_id'] + CAT + HIGH).to_pandas()
    fit = meta.feature1 < pd.Timestamp(CUTOFF)
    maps = {c: {v: i for i, v in enumerate(sorted(meta.loc[fit, c].dropna().unique()))} for c in CAT}
    meta.to_parquet(out / 'train_meta.parquet', index=False)
    del meta
    gc.collect()
    
    for split in ['train', 'test']:
        pf = pq.ParquetFile(data / f'{split}.parquet')
        mm = None
        pos = 0
        for rb in pf.iter_batches(batch_size=65536, columns=numeric + CAT + EMB + ['feature1']):
            t = pa.Table.from_batches([rb])
            X, names, base = transform(t, numeric, maps)
            if mm is None:
                mm = np.lib.format.open_memmap(out / f'{split}.npy', mode='w+', dtype='float32', shape=(pf.metadata.num_rows, X.shape[1]))
                one, _, _ = transform(t.slice(17, 1), numeric, maps)
                np.testing.assert_allclose(one[0], X[17], equal_nan=True, rtol=1e-5)
            mm[pos:pos+len(X)] = X
            pos += len(X)
            print(split, pos, X.shape[1], flush=True)
        mm.flush()
        del mm
        if split == 'test':
            pq.read_table(data / 'test.parquet', columns=['id', 'feature1', 'request_id'] + CAT + HIGH).to_pandas().to_parquet(out / 'test_meta.parquet', index=False)
    
    (out / 'schema.json').write_text(json.dumps({'names': names, 'base': base, 'numeric': numeric, 'categories': CAT, 'maps': maps, 'cutoff': CUTOFF}, indent=2))
    print(f"Features extraction finished. Total features: {len(names)}, Base features: {len(base)}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/task/data')
    p.add_argument('--out', default='features')
    a = p.parse_args()
    build(a.data, a.out)
""",

  "train_priors.py": """\"\"\"Multi-scale Bayesian target encodings and train priors.
Outer temporal holdout, user-grouped inner OOF.
All inference maps are strictly frozen from train.
\"\"\"
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

COLS = ['feature18', 'feature23', 'feature24', 'feature20', 'feature9', 'feature12', 'feature19', 'feature5']

def keys(meta):
    x = meta[COLS].fillna('__MISSING__').copy()
    x['post_lang'] = meta.feature18.fillna('') + '_' + meta.feature6.fillna('')
    x['author_lang'] = meta.feature23.fillna('') + '_' + meta.feature6.fillna('')
    x['author_cat'] = meta.feature23.fillna('') + '_' + meta.feature9.fillna('')
    x['post_cat'] = meta.feature18.fillna('') + '_' + meta.feature9.fillna('')
    x['ent_lang'] = meta.feature24.fillna('') + '_' + meta.feature6.fillna('')
    x['user_lang'] = meta.feature5.fillna('') + '_' + meta.feature6.fillna('')
    x['user_cat'] = meta.feature5.fillna('') + '_' + meta.feature9.fillna('')
    x['user_author'] = meta.feature5.fillna('') + '_' + meta.feature23.fillna('')
    x['author_topic'] = meta.feature23.fillna('') + '_' + meta.feature20.fillna('')
    x['post_topic'] = meta.feature18.fillna('') + '_' + meta.feature20.fillna('')
    x['user_topic'] = meta.feature5.fillna('') + '_' + meta.feature20.fillna('')
    x['ent_cat'] = meta.feature24.fillna('') + '_' + meta.feature9.fillna('')
    return x

def fit_maps(k, y):
    prior = float(np.mean(y))
    maps = {}
    for c in k:
        stats = pd.DataFrame({'key': k[c].to_numpy(), 'y': y}).groupby('key').y.agg(['sum', 'count'])
        maps[c] = stats
    return prior, maps

def apply_maps(k, prior, maps):
    cols = {}
    for c, stats in maps.items():
        counts = k[c].map(stats['count']).fillna(0).to_numpy(np.float32)
        sums = k[c].map(stats['sum']).fillna(0).to_numpy(np.float32)
        for smooth in [5, 25, 100]:
            cols[f'te_{c}_{smooth}'] = (sums + smooth * prior) / (counts + smooth)
        cols[f'count_{c}'] = np.log1p(counts)
    if 'te_feature18_25' in cols and 'te_feature23_25' in cols:
        cols['te_post_diff_author'] = cols['te_feature18_25'] - cols['te_feature23_25']
        cols['te_post_ratio_author'] = cols['te_feature18_25'] / (cols['te_feature23_25'] + 1e-4)
    if 'te_author_topic_25' in cols and 'te_feature20_25' in cols:
        cols['te_author_diff_topic'] = cols['te_author_topic_25'] - cols['te_feature20_25']
        cols['te_author_ratio_topic'] = cols['te_author_topic_25'] / (cols['te_feature20_25'] + 1e-4)
        cols['author_post_count_ratio'] = cols['count_feature18'] - cols['count_feature23']
    if 'te_feature23_25' in cols and 'te_feature9_100' in cols:
        cols['te_author_diff_cat'] = cols['te_feature23_25'] - cols['te_feature9_100']
    return pd.DataFrame(cols)

def oof_and_eval(meta, eval_meta, save):
    k = keys(meta)
    y = meta.watched.to_numpy()
    cols = None
    values = None
    for fold, (it, iv) in enumerate(GroupKFold(5).split(k, y, meta.feature5)):
        p, m = fit_maps(k.iloc[it], y[it])
        z = apply_maps(k.iloc[iv], p, m)
        if values is None:
            values = np.empty((len(k), z.shape[1]), np.float32)
            cols = list(z)
        values[iv] = z.values
        print('prior fold', fold, flush=True)
    p, m = fit_maps(k, y)
    save.mkdir(exist_ok=True, parents=True)
    for c, s in m.items():
        s.to_parquet(save / f'{c}.parquet')
    (save / 'prior.json').write_text(json.dumps({'prior': p, 'columns': cols}))
    return pd.DataFrame(values, columns=cols), apply_maps(keys(eval_meta), p, m)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    a = p.parse_args()
    root = Path(a.features)
    tr = pd.read_parquet(root / 'train_meta.parquet')
    te = pd.read_parquet(root / 'test_meta.parquet')
    cutoff = json.loads((root / 'schema.json').read_text())['cutoff']
    v = (tr.feature1 >= cutoff).to_numpy()
    fit, val = oof_and_eval(tr.loc[~v], tr.loc[v], root / 'maps_valid')
    allval = pd.DataFrame(np.empty((len(tr), fit.shape[1]), np.float32), columns=fit.columns)
    allval.loc[~v] = fit.values
    allval.loc[v] = val.values
    allval.to_parquet(root / 'te_valid.parquet', index=False)
    full, test = oof_and_eval(tr, te, root / 'maps_full')
    full.to_parquet(root / 'te_full.parquet', index=False)
    test.to_parquet(root / 'te_test.parquet', index=False)
    print(f"Priors generated successfully! Features: {test.shape[1]}")

if __name__ == '__main__':
    main()
""",

  "cat_train.py": """\"\"\"GPU CatBoost classifier with high-capacity entity embeddings & Bayesian priors.\"\"\"
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss

def run(a):
    root = Path(a.features)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    sch = json.loads((root / 'schema.json').read_text())
    names = sch['names']
    chosen = sch['base'] if a.block == 'base' else names
    cats = [c for c in chosen if c in sch['categories']]
    idx = [names.index(c) for c in chosen]
    meta = pd.read_parquet(root / 'train_meta.parquet')
    v = (meta.feature1 >= sch['cutoff']).to_numpy()
    y = meta.watched.to_numpy()
    
    X = pd.DataFrame(np.load(root / 'train.npy', mmap_mode='r')[:, idx], columns=chosen)
    for c in cats:
        X[c] = X[c].fillna(-1).astype(np.int32).astype(str)
        
    if a.ids:
        for c in (['feature5', 'feature18', 'feature23'] if a.user else ['feature18', 'feature23']):
            X[c] = meta[c].fillna('__MISSING__')
            cats.append(c)
            
    if a.te:
        X = pd.concat([X, pd.read_parquet(root / ('te_full.parquet' if a.full else 'te_valid.parquet'))], axis=1)
        
    params = dict(iterations=a.rounds, depth=a.depth, learning_rate=a.lr, loss_function='Logloss', eval_metric='AUC',
                  task_type='GPU', devices='0', thread_count=4, random_seed=a.seed, l2_leaf_reg=a.l2,
                  border_count=128, boosting_type='Plain', bootstrap_type='Bernoulli', subsample=a.subsample,
                  one_hot_max_size=20, max_ctr_complexity=a.ctr_complexity, verbose=100, allow_writing_files=False)
                  
    if a.full:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        params['iterations'] = conf['best_rounds']
        model = CatBoostClassifier(**params)
        model.fit(Pool(X, y, cat_features=cats))
        del X
        gc.collect()
        model.save_model(str(out / f'{a.name}_full.cbm'))
        
        Xt = pd.DataFrame(np.load(root / 'test.npy', mmap_mode='r')[:, idx], columns=chosen)
        for c in [c for c in chosen if c in sch['categories']]:
            Xt[c] = Xt[c].fillna(-1).astype(np.int32).astype(str)
            
        if a.ids:
            mt = pd.read_parquet(root / 'test_meta.parquet')
            for c in (['feature5', 'feature18', 'feature23'] if a.user else ['feature18', 'feature23']):
                Xt[c] = mt[c].fillna('__MISSING__')
                
        if a.te:
            Xt = pd.concat([Xt, pd.read_parquet(root / 'te_test.parquet')], axis=1)
            
        pr = model.predict_proba(Pool(Xt, cat_features=cats))[:, 1]
        check = model.predict_proba(Pool(Xt.iloc[:100].iloc[::-1], cat_features=cats))[:, 1]
        np.testing.assert_allclose(check, pr[:100][::-1], rtol=1e-5, atol=1e-6)
        np.save(out / f'{a.name}_test.npy', pr)
        ids = pd.read_parquet(root / 'test_meta.parquet', columns=['id']).id.to_numpy()
        pd.DataFrame({'id': ids, 'watched': pr}).to_csv(Path(a.subs) / f'{a.name}.csv', index=False)
        print(f"CatBoost Full Refit COMPLETE: {a.name}, mean: {pr.mean():.5f}", flush=True)
    else:
        model = CatBoostClassifier(**params)
        model.fit(Pool(X.loc[~v], y[~v], cat_features=cats), eval_set=Pool(X.loc[v], y[v], cat_features=cats), early_stopping_rounds=150)
        pr = model.predict_proba(Pool(X.loc[v], cat_features=cats))[:, 1]
        metrics = {'auc': roc_auc_score(y[v], pr), 'logloss': log_loss(y[v], pr), 'best_rounds': model.get_best_iteration() + 1, 'params': params, 'block': a.block, 'te': a.te, 'ids': a.ids}
        print(json.dumps(metrics, indent=2), flush=True)
        (out / f'{a.name}_validation.json').write_text(json.dumps(metrics, indent=2))
        model.save_model(str(out / f'{a.name}_valid.cbm'))
        np.save(out / f'{a.name}_valid.npy', pr)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--subs', default='submissions')
    p.add_argument('--name', default='cat_base')
    p.add_argument('--block', choices=['base', 'all'], default='base')
    p.add_argument('--full', action='store_true')
    p.add_argument('--ids', action='store_true')
    p.add_argument('--user', action='store_true')
    p.add_argument('--te', action='store_true')
    p.add_argument('--rounds', type=int, default=2200)
    p.add_argument('--depth', type=int, default=7)
    p.add_argument('--lr', type=float, default=0.045)
    p.add_argument('--l2', type=float, default=12.0)
    p.add_argument('--ctr-complexity', type=int, default=1)
    p.add_argument('--subsample', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=42)
    run(p.parse_args())
""",

  "lgb_train.py": """\"\"\"LightGBM leaf-wise gradient boosting model with Bayesian priors.\"\"\"
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

def run(a):
    root = Path(a.features)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    sch = json.loads((root / 'schema.json').read_text())
    names = sch['names']
    chosen = sch['base'] if a.block == 'base' else names
    idx = [names.index(c) for c in chosen]
    cats = [chosen.index(c) for c in chosen if c in sch['categories']]
    meta = pd.read_parquet(root / 'train_meta.parquet')
    v = (meta.feature1 >= sch['cutoff']).to_numpy()
    y = meta.watched.to_numpy()
    
    X = np.load(root / 'train.npy', mmap_mode='r')[:, idx].copy(order='C')
    cols = list(chosen)
    if a.te:
        te = pd.read_parquet(root / ('te_full.parquet' if a.full else 'te_valid.parquet'))
        X = np.column_stack([X, te.values.astype(np.float32)])
        cols += list(te.columns)
        
    params = dict(
        objective='lambdarank' if a.ranker else 'binary',
        metric='ndcg' if a.ranker else 'auc',
        boosting_type='gbdt',
        learning_rate=a.lr,
        num_leaves=a.num_leaves,
        max_depth=a.depth,
        feature_fraction=0.7,
        bagging_fraction=0.8,
        bagging_freq=1,
        min_child_samples=50,
        n_jobs=4,
        seed=a.seed,
        verbose=-1
    )
    
    if a.full:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        rounds = conf['best_rounds']
        groups = meta.groupby('request_id', sort=False).size().values if a.ranker else None
        ds = lgb.Dataset(X, label=y, group=groups, feature_name=cols, categorical_feature=cats, free_raw_data=True)
        del X
        gc.collect()
        model = lgb.train(params, ds, num_boost_round=rounds)
        del ds
        gc.collect()
        model.save_model(str(out / f'{a.name}_full.txt'))
        
        Xt = np.load(root / 'test.npy', mmap_mode='r')[:, idx].copy(order='C')
        if a.te:
            te_test = pd.read_parquet(root / 'te_test.parquet').values.astype(np.float32)
            Xt = np.column_stack([Xt, te_test])
        pr = model.predict(Xt)
        check = model.predict(Xt[:100][::-1])
        np.testing.assert_allclose(check, pr[:100][::-1], rtol=1e-5, atol=1e-6)
        np.save(out / f'{a.name}_test.npy', pr)
        ids = pd.read_parquet(root / 'test_meta.parquet', columns=['id']).id.to_numpy()
        pd.DataFrame({'id': ids, 'watched': pr}).to_csv(Path(a.subs) / f'{a.name}.csv', index=False)
        print(f"LightGBM Full Refit COMPLETE: {a.name}, mean: {pr.mean():.5f}", flush=True)
    else:
        groups_tr = meta.loc[~v].groupby('request_id', sort=False).size().values if a.ranker else None
        groups_val = meta.loc[v].groupby('request_id', sort=False).size().values if a.ranker else None
        d_tr = lgb.Dataset(X[~v], label=y[~v], group=groups_tr, feature_name=cols, categorical_feature=cats, free_raw_data=True)
        d_val = lgb.Dataset(X[v], label=y[v], group=groups_val, reference=d_tr, feature_name=cols, categorical_feature=cats, free_raw_data=True)
        del X
        gc.collect()
        callbacks = [lgb.early_stopping(150, verbose=False)]
        model = lgb.train(params, d_tr, num_boost_round=a.rounds, valid_sets=[d_val], callbacks=callbacks)
        Xv = np.load(root / 'train.npy', mmap_mode='r')[v][:, idx].copy(order='C')
        if a.te:
            te_v = pd.read_parquet(root / 'te_valid.parquet').iloc[v].values.astype(np.float32)
            Xv = np.column_stack([Xv, te_v])
        pr = model.predict(Xv)
        metrics = {'auc': roc_auc_score(y[v], pr), 'logloss': log_loss(y[v], pr), 'best_rounds': model.best_iteration, 'params': params, 'block': a.block, 'te': a.te}
        print(json.dumps(metrics, indent=2), flush=True)
        (out / f'{a.name}_validation.json').write_text(json.dumps(metrics, indent=2))
        model.save_model(str(out / f'{a.name}_valid.txt'))
        np.save(out / f'{a.name}_valid.npy', pr)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--subs', default='submissions')
    p.add_argument('--name', default='lgb_base')
    p.add_argument('--block', choices=['base', 'all'], default='base')
    p.add_argument('--te', action='store_true')
    p.add_argument('--full', action='store_true')
    p.add_argument('--rounds', type=int, default=2000)
    p.add_argument('--num-leaves', type=int, default=63)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--ranker', action='store_true')
    p.add_argument('--lr', type=float, default=0.038)
    p.add_argument('--seed', type=int, default=42)
    run(p.parse_args())
""",

  "neural_train.py": """\"\"\"Compact Deep & Cross Network (DCN-V2) with memory-safe in-place preprocessing.\"\"\"
import argparse
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, log_loss

class Network(nn.Module):
    def __init__(self, n, cardinalities, drop=0.25, width=256, input_drop=0.0):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, min(24, max(3, int(c**0.25) * 3))) for c in cardinalities])
        size = n + sum(e.embedding_dim for e in self.emb)
        self.input_drop = nn.Dropout(input_drop)
        self.cross = nn.ModuleList([nn.Sequential(nn.Linear(size, 64, bias=False), nn.Linear(64, size)) for _ in range(2)])
        self.deep = nn.Sequential(nn.Linear(size, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(drop),
                                 nn.Linear(width, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(drop),
                                 nn.Linear(128, 64), nn.SiLU())
        self.out = nn.Linear(size + 64, 1)
        nn.init.constant_(self.out.bias, -3)

    def forward(self, x, c):
        x = self.input_drop(torch.cat([x] + [e(c[:, i]) for i, e in enumerate(self.emb)], dim=1))
        z = x
        for f in self.cross:
            z = z + x * f(z) * 0.1
        return self.out(torch.cat([z, self.deep(x)], dim=1)).squeeze(1)

def preprocess(X, cidx, fit=None, stats=None):
    C = np.nan_to_num(X[:, cidx], nan=-1).astype(np.int64) + 1
    X = np.delete(X, cidx, axis=1)
    if stats is None:
        missing = np.flatnonzero(np.isnan(X[fit]).mean(0) > 0.005)
    else:
        missing = stats['missing']
    indicators = np.isnan(X[:, missing]).astype(np.float32)
    np.nan_to_num(X, copy=False, nan=0.0)
    sign = np.sign(X)
    np.abs(X, out=X)
    np.log1p(X, out=X)
    X *= sign
    if stats is None:
        mean = np.mean(X[fit], axis=0)
        std = np.std(X[fit], axis=0)
        mean = np.nan_to_num(mean)
        std = np.maximum(np.nan_to_num(std), 0.02)
        stats = {'mean': mean, 'std': std, 'missing': missing}
    X -= stats['mean']
    X /= stats['std']
    np.clip(X, -8, 8, out=X)
    return np.column_stack([X, indicators]), C, stats

def predict(model, X, C, idx):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), 8192):
            ix = idx[s:s+8192]
            out.append(model(X[ix], C[ix]).sigmoid().cpu().numpy())
    return np.concatenate(out)

def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    root = Path(a.features)
    out = Path(a.out)
    sch = json.loads((root / 'schema.json').read_text())
    meta = pd.read_parquet(root / 'train_meta.parquet', columns=['watched', 'feature1'])
    y = meta.watched.to_numpy(np.float32)
    v = (meta.feature1 >= sch['cutoff']).to_numpy()
    fit = np.flatnonzero(~v)
    valid = np.flatnonzero(v)
    names = sch['base'] if a.block == 'base' else sch['names']
    cidx = [names.index(c) for c in sch['categories']]
    sel = [sch['names'].index(c) for c in names]
    cards = [max(sch['maps'][c].values()) + 2 for c in sch['categories']]
    raw = np.load(root / 'train.npy', mmap_mode='r')[:, sel].copy()
    
    if a.full:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        a.epochs = conf['best_epoch']
        fit = np.arange(len(y))
        
    if a.te:
        te_df = pd.read_parquet(root / ('te_full.parquet' if a.full else 'te_valid.parquet'))
        raw = np.column_stack([raw, te_df.values.astype(np.float32)])
        
    X, C, stats = preprocess(raw, cidx, fit=fit)
    del raw
    gc.collect()
    np.savez(out / f'{a.name}_{"full" if a.full else "valid"}_scaler.npz', **stats)
    
    X = torch.tensor(X, device='cuda')
    C = torch.tensor(C, device='cuda')
    Y = torch.tensor(y, device='cuda')
    model = Network(X.shape[1], cards, drop=a.dropout, width=a.width, input_drop=a.input_drop).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    best = 0
    best_epoch = 0
    history = []
    
    for epoch in range(1, a.epochs + 1):
        tic = time.time()
        model.train()
        order = np.random.permutation(fit)
        loss_sum = 0
        lr = a.lr * (0.8 ** max(0, epoch - 2))
        for group in opt.param_groups:
            group['lr'] = lr
        for s in range(0, len(order), a.batch):
            ix = order[s:s+a.batch]
            if len(ix) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            logits = model(X[ix], C[ix])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, Y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            loss_sum += loss.item() * len(ix)
        if not a.full:
            pr = predict(model, X, C, valid)
            auc = roc_auc_score(y[valid], pr)
            print(f"Epoch {epoch:2d} | Loss: {loss_sum/len(fit):.5f} | Holdout AUC: {auc:.5f} | Sec: {time.time()-tic:.1f}", flush=True)
            history.append({'epoch': epoch, 'auc': auc, 'loss': loss_sum / len(fit)})
            if auc > best:
                best = auc
                best_epoch = epoch
                torch.save(model.state_dict(), out / f'{a.name}_valid.pt')
                np.save(out / f'{a.name}_valid.npy', pr)
            if epoch - best_epoch >= 4:
                break
        else:
            print(f"Refit Epoch {epoch:2d} | Loss: {loss_sum/len(fit):.5f}", flush=True)
            
    if not a.full:
        (out / f'{a.name}_validation.json').write_text(json.dumps({'auc': best, 'best_epoch': best_epoch, 'history': history, 'args': vars(a), 'input_dim': X.shape[1], 'cards': cards}, indent=2))
    else:
        torch.save(model.state_dict(), out / f'{a.name}_full.pt')
        del X, C, Y
        gc.collect()
        torch.cuda.empty_cache()
        raw = np.load(root / 'test.npy', mmap_mode='r')[:, sel].copy()
        if a.te:
            te_test = pd.read_parquet(root / 'te_test.parquet').values.astype(np.float32)
            raw = np.column_stack([raw, te_test])
        X, C, _ = preprocess(raw, cidx, stats=stats)
        del raw
        X = torch.tensor(X, device='cuda')
        C = torch.tensor(C, device='cuda')
        pr = predict(model, X, C, np.arange(len(X)))
        check = predict(model, X, C, np.arange(99, -1, -1))
        np.testing.assert_allclose(check, pr[:100][::-1], rtol=1e-4, atol=1e-7)
        np.save(out / f'{a.name}_test.npy', pr)
        print(f"DCN-V2 Full Refit COMPLETE: {a.name}, mean: {pr.mean():.5f}", flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--name', default='dcn1')
    p.add_argument('--full', action='store_true')
    p.add_argument('--te', action='store_true')
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--dropout', type=float, default=0.25)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--input-drop', type=float, default=0.0)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--block', choices=['base', 'all'], default='base')
    run(p.parse_args())
""",

  "row_train.py": """\"\"\"GPU XGBoost histogram learner with full Bayesian priors.\"\"\"
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, log_loss

def run(a):
    root = Path(a.features)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    schema = json.loads((root / 'schema.json').read_text())
    names = schema['names']
    meta = pd.read_parquet(root / 'train_meta.parquet', columns=['watched', 'feature1'])
    y = meta.watched.to_numpy()
    v = (meta.feature1 >= schema['cutoff']).to_numpy()
    selected = list(schema['base']) if a.block == 'base' else list(names)
    idx = [names.index(c) for c in selected]
    X = np.load(root / 'train.npy', mmap_mode='r')[:, idx].copy(order='C')
    
    if a.te:
        te = pd.read_parquet(root / ('te_full.parquet' if a.full else 'te_valid.parquet'))
        X = np.column_stack([X, te.values])
        selected += list(te.columns)
        
    types = ['c' if c in schema['categories'] else 'q' for c in selected]
    params = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist', device=a.device,
                  learning_rate=a.lr, max_depth=a.depth, subsample=0.8, colsample_bytree=0.65,
                  min_child_weight=15, reg_lambda=15, max_bin=256, seed=a.seed, nthread=4, max_cat_to_onehot=16)
                  
    if a.full:
        config = json.loads((out / f'{a.name}_validation.json').read_text())
        rounds = config['best_rounds']
        d = xgb.QuantileDMatrix(X, y, feature_names=selected, feature_types=types, enable_categorical=True)
        del X
        gc.collect()
        model = xgb.train(params, d, rounds, verbose_eval=100)
        del d
        gc.collect()
        model.save_model(out / f'{a.name}_full.ubj')
        Xt = np.load(root / 'test.npy', mmap_mode='r')[:, idx].copy(order='C')
        if a.te:
            Xt = np.column_stack([Xt, pd.read_parquet(root / 'te_test.parquet').values])
        dm = xgb.DMatrix(Xt, feature_names=selected, feature_types=types, enable_categorical=True)
        pr = model.predict(dm)
        s = np.arange(0, len(Xt), max(1, len(Xt) // 100))[:100][::-1]
        check = model.predict(xgb.DMatrix(Xt[s], feature_names=selected, feature_types=types, enable_categorical=True))
        np.testing.assert_allclose(check, pr[s], rtol=1e-5, atol=1e-6)
        ids = pd.read_parquet(root / 'test_meta.parquet', columns=['id']).id.to_numpy()
        assert len(np.unique(ids)) == len(ids) and np.isfinite(pr).all() and ((pr >= 0) & (pr <= 1)).all()
        np.save(out / f'{a.name}_test.npy', pr)
        path = Path(a.subs) / f'{a.name}.csv'
        path.parent.mkdir(exist_ok=True, parents=True)
        pd.DataFrame({'id': ids, 'watched': pr}).to_csv(path, index=False)
        (out / f'{a.name}_submission.json').write_text(json.dumps({'file': str(path), 'rows': len(pr), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'rounds': rounds, 'batch_invariance': 'passed'}, indent=2))
        print(f"XGBoost Full Refit COMPLETE: {a.name}, mean: {pr.mean():.5f}", flush=True)
    else:
        d = xgb.QuantileDMatrix(X[~v], y[~v], feature_names=selected, feature_types=types, enable_categorical=True)
        dv = xgb.QuantileDMatrix(X[v], y[v], ref=d, feature_names=selected, feature_types=types, enable_categorical=True)
        del X
        gc.collect()
        tic = time.time()
        model = xgb.train(params, d, a.rounds, evals=[(dv, 'valid')], early_stopping_rounds=120, verbose_eval=100)
        best = model[:model.best_iteration + 1]
        pr = best.predict(dv)
        metrics = dict(auc=roc_auc_score(y[v], pr), logloss=log_loss(y[v], pr), best_rounds=model.best_iteration + 1,
                      train_rows=int((~v).sum()), valid_rows=int(v.sum()), params=params, block=a.block, te=a.te,
                      seconds=time.time() - tic, features=len(selected), cutoff=schema['cutoff'])
        print(json.dumps(metrics, indent=2), flush=True)
        (out / f'{a.name}_validation.json').write_text(json.dumps(metrics, indent=2))
        best.save_model(out / f'{a.name}_valid.ubj')
        np.save(out / f'{a.name}_valid.npy', pr)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--subs', default='submissions')
    p.add_argument('--name', default='xgb_priors')
    p.add_argument('--block', choices=['base', 'all'], default='base')
    p.add_argument('--te', action='store_true')
    p.add_argument('--full', action='store_true')
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--lr', type=float, default=0.038)
    p.add_argument('--rounds', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())
""",

  "blend.py": """\"\"\"Convex probability blending AND Percentile Rank Averaging.\"\"\"
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, log_loss

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='champion_v11_row_champion')
    p.add_argument('--weights', default='{}')
    p.add_argument('--weights-file')
    p.add_argument('--data', default='/task/data')
    p.add_argument('--test', action='store_true')
    a = p.parse_args()
    
    w = json.loads(Path(a.weights_file).read_text() if a.weights_file else a.weights)
    tot = sum(w.values())
    assert tot > 0, 'Sum of weights must be positive'
    w = {k: float(v) / tot for k, v in w.items()}
    sp = 'test' if a.test else 'valid'
    
    preds_dict = {n: np.load(f'artifacts/{n}_{sp}.npy') for n in w.keys()}
    pr = sum(preds_dict[n] * weight for n, weight in w.items())
    np.save(f'artifacts/{a.name}_{sp}.npy', pr)
    info = {'name': a.name, 'weights': w}
    
    if not a.test:
        meta = pd.read_parquet('features/train_meta.parquet', columns=['watched', 'feature1'])
        meta = meta.loc[meta.feature1 >= '2026-10-27 18:00:00']
        y = meta.watched.to_numpy()
        info.update(auc=roc_auc_score(y, pr), logloss=log_loss(y, pr))
        # Also compute Rank Average AUC on holdout
        r_sum = sum((rankdata(preds_dict[n]) / len(preds_dict[n])) * weight for n, weight in w.items())
        info.update(rank_auc=roc_auc_score(y, r_sum))
        for low, high in [('2026-10-27 18:00:00', '2026-10-28 06:00:00'), ('2026-10-28 06:00:00', '2026-10-28 18:00:00')]:
            mask = ((meta.feature1 >= low) & (meta.feature1 < high)).to_numpy()
            info[f'auc_{low}'] = roc_auc_score(y[mask], pr[mask])
    else:
        ids = pd.read_parquet('features/test_meta.parquet', columns=['id']).id.to_numpy()
        pr = np.clip(pr, 1e-7, 1.0 - 1e-7)
        assert len(pr) == len(ids) and len(np.unique(ids)) == len(ids) and np.isfinite(pr).all()
        # Save linear blend
        path = Path(f'submissions/{a.name}.csv')
        df_out = pd.DataFrame({'id': ids, 'watched': pr})
        df_out.to_csv(path, index=False)
        
        # Also compute percentile rank average
        r_pr = rankdata(pr) / len(pr)
        df_rank = pd.DataFrame({'id': ids, 'watched': r_pr})
        rank_path = Path('submissions/submission_rank_apex.csv')
        df_rank.to_csv(rank_path, index=False)
        
        # Save both to working dir
        df_out.to_csv('submission_row_champion.csv', index=False)
        df_rank.to_csv('submission.csv', index=False)
        if Path('/kaggle/working').exists():
            df_out.to_csv('/kaggle/working/submission_row_champion.csv', index=False)
            df_rank.to_csv('/kaggle/working/submission_rank_apex.csv', index=False)
            df_rank.to_csv('/kaggle/working/submission.csv', index=False)
            
        # Save Rank-Averaged submission
        r_sum = sum((rankdata(preds_dict[n]) / len(preds_dict[n])) * weight for n, weight in w.items())
        rank_path = Path('submissions/submission_rank_apex.csv')
        df_rank = pd.DataFrame({'id': ids, 'watched': r_sum})
        df_rank.to_csv(rank_path, index=False)
        if Path('/kaggle/working').exists():
            df_rank.to_csv('/kaggle/working/submission_rank_apex.csv', index=False)
            
        sample = pd.read_csv(Path(a.data) / 'sample_submission.csv', usecols=['id'])
        assert np.array_equal(ids, sample.id.to_numpy())
        info.update(rows=len(pr), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), mean=float(pr.mean()), min=float(pr.min()), max=float(pr.max()))
    
    Path(f'artifacts/{a.name}_{sp}.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)

if __name__ == '__main__':
    main()
"""
}

for name, src in SOURCES.items():
    Path(name).write_text(src)
print(f"[{time.strftime('%X')}] Materialized {len(SOURCES)} audited modular scripts.")

# Detect DATA_DIR
DATA_DIR = None
for candidate in [
    Path("/kaggle/input/sharechat"),
    Path("/kaggle/input/competitions/sharechat"),
    Path("./sharechat_data"),
    Path(".")
]:
    if (candidate / "train.parquet").exists() and (candidate / "test.parquet").exists():
        DATA_DIR = candidate
        break

if DATA_DIR is None:
    raise FileNotFoundError("Could not locate train.parquet and test.parquet!")

print(f"[{time.strftime('%X')}] Detected DATA_DIR: {DATA_DIR.resolve()}")
for d in ["features", "artifacts", "submissions"]:
    Path(d).mkdir(exist_ok=True, parents=True)

def run_step(script, args):
    cmd = [sys.executable, script] + args
    print(f"[{time.strftime('%X')}] RUNNING SUBPROCESS: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[{time.strftime('%X')}] COMPLETED in {time.time() - t0:.1f}s", flush=True)

# 3. Synthetic Batch Invariance Smoke Test
run_step("smoke_test.py", [])

# 4. Feature Extraction & Priors (Process-Isolated)
run_step("row_features.py", ["--data", str(DATA_DIR.resolve())])
run_step("train_priors.py", [])

# 5. Train Diverse 6-Model Zoo Across 4 Algorithm Families
models_config = [
    # 1. CatBoost Depth 7 Priors (seed 42, l2 12)
    ("cat_priors",    ["cat_train.py", ["--name", "cat_priors", "--te", "--ids", "--rounds", "2200", "--depth", "7", "--lr", "0.045", "--l2", "12.0", "--seed", "42"]]),
    # 2. CatBoost Depth 8 Seed 17 (Deep Non-linear, Priors + IDs, seed 17, l2 15) - Best v10 Single Model (0.83951 CV)
    ("cat_deep8_s17", ["cat_train.py", ["--name", "cat_deep8_s17", "--te", "--ids", "--rounds", "2500", "--depth", "8", "--lr", "0.035", "--l2", "15.0", "--seed", "17"]]),
    # 3. CatBoost Depth 8 Seed 42 (Orthogonal Seed, Deep Non-linear, Priors + IDs, seed 42, l2 15)
    ("cat_deep8_s42", ["cat_train.py", ["--name", "cat_deep8_s42", "--te", "--ids", "--rounds", "2500", "--depth", "8", "--lr", "0.035", "--l2", "15.0", "--seed", "42"]]),
    # 4. CatBoost Depth 7 Seed 123 (Anchor Seed from 0.83416 record, l2 14) - (0.83922 CV)
    ("cat_seed123",   ["cat_train.py", ["--name", "cat_seed123", "--te", "--ids", "--rounds", "2200", "--depth", "7", "--lr", "0.042", "--l2", "14.0", "--seed", "123"]]),
    # 5. CatBoost Depth 7 with 2nd-Order CTR Complexity (Pairwise Category Interactions, seed 77)
    ("cat_ctr2",      ["cat_train.py", ["--name", "cat_ctr2", "--te", "--ids", "--rounds", "2000", "--depth", "7", "--lr", "0.045", "--l2", "15.0", "--ctr-complexity", "2", "--seed", "77"]]),
    # 6. LightGBM Leaf-Wise 127 Leaves (Depth 8, Priors, 127 leaves for high interaction capacity)
    ("lgb_leaf127",   ["lgb_train.py", ["--name", "lgb_leaf127", "--block", "base", "--te", "--num-leaves", "127", "--depth", "8", "--lr", "0.035", "--rounds", "2200", "--seed", "42"]]),
    # 7. PyTorch DCN-V2 (Neural Deep & Cross, Width 256, Dropout 0.20, Orthogonal Embedding Signal) - (0.83540 CV)
    ("dcn1",          ["neural_train.py", ["--name", "dcn1", "--block", "base", "--te", "--width", "256", "--dropout", "0.20", "--lr", "0.001", "--seed", "42"]]),
    # 8. GPU XGBoost Histogram (Depth 7, Hist Trees, Priors) - (0.83200 CV)
    ("xgb_priors",    ["row_train.py", ["--name", "xgb_priors", "--block", "base", "--te", "--depth", "7", "--lr", "0.035", "--rounds", "2200", "--seed", "42"]])
]

model_names = [m[0] for m in models_config]

for name, (script, args) in models_config:
    print(f"\n=== [MODEL {name}] Validation Fitting ===", flush=True)
    run_step(script, args)
    print(f"=== [MODEL {name}] Full Dataset Refit ===", flush=True)
    run_step(script, args + ["--full"])

# 6. Nelder-Mead Optimal Stacking Optimization
print(f"\n[{time.strftime('%X')}] === Running Nelder-Mead Stacking Optimization on Holdout ===")
meta = pd.read_parquet("features/train_meta.parquet", columns=["watched", "feature1"])
cutoff = json.loads(Path("features/schema.json").read_text())["cutoff"]
meta = meta.loc[meta.feature1 >= cutoff]
y_val = meta.watched.to_numpy()

val_preds = {m: np.load(f"artifacts/{m}_valid.npy") for m in model_names}

for m in model_names:
    auc_m = roc_auc_score(y_val, val_preds[m])
    loss_m = log_loss(y_val, val_preds[m])
    print(f"  * {m:14s} | Holdout AUC: {auc_m:.5f} | LogLoss: {loss_m:.5f}")

def neg_auc(w):
    w = np.maximum(w, 0)
    w_sum = np.sum(w) + 1e-8
    b = sum(w[i] * val_preds[m] for i, m in enumerate(model_names)) / w_sum
    return -roc_auc_score(y_val, b)

init_w = [1.0 / len(model_names)] * len(model_names)
res = minimize(neg_auc, init_w, method="Nelder-Mead", options={"maxiter": 500})
opt_w = np.maximum(res.x, 0)
if np.sum(opt_w) > 0:
    opt_w = opt_w / np.sum(opt_w)
else:
    opt_w = np.ones(len(model_names)) / len(model_names)

weights_dict = {m: float(opt_w[i]) for i, m in enumerate(model_names)}
Path("artifacts/final_weights.json").write_text(json.dumps(weights_dict, indent=2))

val_blend = sum(opt_w[i] * val_preds[m] for i, m in enumerate(model_names))
blend_auc = roc_auc_score(y_val, val_blend)
blend_loss = log_loss(y_val, val_blend)

print(f"\n=======================================================")
print(f"  CHAMPION OPTIMAL STACKING PERFORMANCE (v11 CHAMPION)")
print(f"  Optimal Weights: {weights_dict}")
print(f"  Holdout ROC-AUC: {blend_auc:.5f}")
print(f"  Holdout LogLoss: {blend_loss:.5f}")
print(f"=======================================================\n")

# 7. Final Test Blending & Rank Averaging
blend_args = ["--name", "champion_v11_row_champion", "--weights-file", "artifacts/final_weights.json", "--data", str(DATA_DIR.resolve())]
run_step("blend.py", blend_args)
run_step("blend.py", blend_args + ["--test"])

print(f"\n>>> V11 DUAL CANDIDATE SUBMISSIONS READY <<<")
for sub in ["submission_row_champion.csv", "submission_rank_apex.csv", "submission.csv"]:
    p = Path(f"/kaggle/working/{sub}")
    if not p.exists():
        p = Path(f"submissions/{sub}")
    if p.exists():
        df = pd.read_csv(p)
        print(f"  {sub:32s} | Rows: {len(df):,} | Mean: {df.watched.mean():.5f} | Range: [{df.watched.min():.5f}, {df.watched.max():.5f}]")

print(f"[{time.strftime('%X')}] All v11 operations completed successfully!")
