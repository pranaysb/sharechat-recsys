"""
ShareChat RecSys Challenge 2026 - Grandmaster True-Signal Pipeline v12
Author: pranaysb
Strict Serving-Time Row Independence: Zero cross-row grouping, zero test leakage, zero non-stationary DoW drift.
Key Upgrades:
  1. True embedding alignment pairs ((32,43), (30,46), (31,44)) + all 49 pair summaries + --block all raw coords
  2. Verified top-gain numeric interaction clusters ((334,335), (418,419), (492,493), (429,430), (357,358), (53,54), (514,515))
  3. Hierarchical Bayesian Shrinkage TEs (f22_25 -> topic -> author -> post) + user x content crosses + post velocity
  4. Dropped day-of-week drift & leaked GroupKFold user TEs & duplicate feature24
  5. High-regularization LightGBM & XGBoost (low-card native cats only + strong L2/min_child) so they train 1500+ rounds
  6. Regularized DCN-V2 (--block all) + ResMLP orthogonal neural nets with CosineAnnealingLR & CPU->GPU batch streaming
  7. Cold-Start Unseen-Post CatBoost Specialist (--no-post-id) + Logit-space multi-start stacking optimization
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
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, log_loss

print(f"[{time.strftime('%X')}] Loaded ShareChat RecSys Pipeline v12 (Grandmaster True-Signal) definitions.")

SOURCES = {
  "smoke_test.py": """\"\"\"Synthetic-only release tests: verifies row-local batch invariance.\"\"\"
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from row_features import transform, EMB, CAT, NUM_PAIRS
from neural_train import Network

def main():
    rng = np.random.default_rng(7)
    base_num = ['feature3', 'feature37', 'feature38', 'feature39', 'feature50', 'feature53', 'feature54', 'feature55', 'feature56']
    extra_num = sorted({f'feature{x}' for a, b in NUM_PAIRS for x in (a, b)})
    num = sorted(set(base_num) | set(extra_num))
    data = {c: pa.array(rng.normal(size=4).astype('float32')) for c in num}
    maps = {c: {'synthetic_a': 0, 'synthetic_b': 1} for c in CAT}
    data.update({c: pa.array(['synthetic_a', 'synthetic_b', None, 'synthetic_a']) for c in CAT})
    data.update({c: pa.array(rng.normal(size=(4, 32)).tolist(), type=pa.list_(pa.float32())) for c in EMB})
    data['feature1'] = pa.array(pd.date_range('2000-01-01', periods=4, freq='h'))
    t = pa.table(data)
    x, _, _ = transform(t, num, maps)
    for i in range(4):
        one, _, _ = transform(t.slice(i, 1), num, maps)
        np.testing.assert_allclose(x[i], one[0], equal_nan=True, rtol=1e-5)

    torch.manual_seed(7)
    for arch in ['dcn', 'resmlp']:
        model = Network(12, [5, 6], arch=arch).eval()
        xt = torch.randn(4, 12)
        ct = torch.tensor([[0, 1], [2, 3], [4, 5], [1, 2]])
        with torch.no_grad():
            p = model(xt, ct)
            for i in range(4):
                torch.testing.assert_close(p[i:i+1], model(xt[i:i+1], ct[i:i+1]), rtol=1e-5, atol=1e-6)
    print('PASS: synthetic feature and dual neural architecture batch invariance.')

if __name__ == '__main__':
    main()
""",

  "row_features.py": """\"\"\"Strictly row-wise feature extraction. Zero cross-row grouping, zero DoW drift.\"\"\"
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

# Verified highest-gain embedding cross pairs + geometric complements
KEY_EMB_PAIRS = [
    ('feature32', 'feature43'),
    ('feature30', 'feature46'),
    ('feature31', 'feature44'),
    ('feature29', 'feature43'),
    ('feature32', 'feature46'),
    ('feature28', 'feature42'),
    ('feature27', 'feature41'),
]
PROD_EMB_PAIRS = [('feature32', 'feature43'), ('feature30', 'feature46'), ('feature31', 'feature44')]

# Top-gain numeric feature clusters from XGBoost / Row-D5 diagnostics
NUM_PAIRS = [
    (53, 54), (492, 493), (418, 419), (417, 418),
    (334, 335), (332, 334), (428, 429), (429, 430), (430, 431),
    (356, 357), (357, 358), (358, 359), (350, 352),
    (514, 515), (510, 511), (150, 151), (103, 104), (478, 479),
    (50, 53), (50, 54), (55, 56), (37, 38), (37, 39)
]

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

    all_cos = []
    all_dot = []
    all_l2 = []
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
            all_cos.append(c_val)
            all_dot.append(d)
            all_l2.append(l2)

    # Full 7x7 summary invariants
    cmat = np.column_stack(all_cos)
    dmat = np.column_stack(all_dot)
    lmat = np.column_stack(all_l2)
    vals['cos_all_mean'] = np.nanmean(cmat, axis=1)
    vals['cos_all_max']  = np.nanmax(cmat, axis=1)
    vals['cos_all_min']  = np.nanmin(cmat, axis=1)
    vals['cos_all_std']  = np.nanstd(cmat, axis=1)
    vals['dot_all_mean'] = np.nanmean(dmat, axis=1)
    vals['dot_all_max']  = np.nanmax(dmat, axis=1)
    vals['l2_all_mean']  = np.nanmean(lmat, axis=1)
    vals['l2_all_min']   = np.nanmin(lmat, axis=1)

    # High-signal verified pairs summary & ratios
    key_cos = []
    key_dot = []
    key_l2 = []
    for u, p in KEY_EMB_PAIRS:
        vals[f'norm_ratio_{u}_{p}'] = norms[u] / (norms[p] + 1e-6)
        vals[f'l1_{u}_{p}'] = np.sum(np.abs(M[u] - M[p]), axis=1)
        key_cos.append(cos_dict[(u, p)])
        key_dot.append(dot_dict[(u, p)])
        key_l2.append(l2_dict[(u, p)])
    vals['cos_key_mean'] = np.nanmean(np.column_stack(key_cos), axis=1)
    vals['dot_key_mean'] = np.nanmean(np.column_stack(key_dot), axis=1)
    vals['l2_key_mean']  = np.nanmean(np.column_stack(key_l2), axis=1)

    # Stationary intra-day temporal features ONLY (Zero DoW extrapolation drift!)
    time_series = t['feature1'].to_pandas().dt
    vals['minute'] = time_series.minute.to_numpy(np.float32)
    hour = time_series.hour.to_numpy(np.float32)
    vals['hour'] = hour
    vals['hour_sin'] = np.sin(hour * 2.0 * np.pi / 24.0).astype(np.float32)
    vals['hour_cos'] = np.cos(hour * 2.0 * np.pi / 24.0).astype(np.float32)
    vals['is_evening'] = ((hour >= 18) | (hour <= 2)).astype(np.float32)

    vals['numeric_missing'] = np.isnan(np.stack([vals[c] for c in numeric], axis=1)).sum(1).astype(np.float32)
    vals['embedding_missing'] = np.isnan(np.stack(list(norms.values()), axis=1)).sum(1).astype(np.float32)

    for a, b in NUM_PAIRS:
        if f'feature{a}' in vals and f'feature{b}' in vals:
            xa, xb = vals[f'feature{a}'], vals[f'feature{b}']
            vals[f'ratio_{a}_{b}'] = xa / (np.abs(xb) + 1.0)
            vals[f'diff_{a}_{b}'] = xa - xb
            vals[f'logdiff_{a}_{b}'] = np.log1p(np.maximum(xa, 0)) - np.log1p(np.maximum(xb, 0))

    base_names = list(vals)

    # Extended block (--block all): full 448 embedding dimensions + true aligned elementwise products
    for c in EMB:
        for j in range(32):
            vals[f'{c}_dim{j}'] = M[c][:, j]

    for u, p in PROD_EMB_PAIRS:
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
            pq.read_table(data / 'test.parquet', columns=['id', 'feature1'] + CAT + HIGH).to_pandas().to_parquet(out / 'test_meta.parquet', index=False)

    (out / 'schema.json').write_text(json.dumps({'names': names, 'base': base, 'numeric': numeric, 'categories': CAT, 'maps': maps, 'cutoff': CUTOFF}, indent=2))
    print(f"Features extraction finished. Total features: {len(names)}, Base features: {len(base)}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/task/data')
    p.add_argument('--out', default='features')
    a = p.parse_args()
    build(a.data, a.out)
""",

  "train_priors.py": """\"\"\"Hierarchical Bayesian Target Encodings + User x Content Crosses + Post Velocity.
Zero duplicate feature24, zero GroupKFold feature5 leaks.
\"\"\"
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

BASE_COLS = ['feature18', 'feature23', 'feature20', 'feature19', 'feature21', 'feature22', 'feature25',
             'feature9', 'feature10', 'feature11', 'feature12', 'feature13', 'feature14', 'feature6', 'feature7']

def keys(meta):
    x = pd.DataFrame(index=meta.index)
    for c in BASE_COLS:
        x[c] = meta[c].fillna('__NA__').astype(str)
    hb = (meta['feature1'].dt.hour // 6).astype(str)
    # Content hierarchy + User x Content crosses + Diurnal crosses
    x['f22_25']    = x['feature22'] + '_' + x['feature25']
    x['f20_22']    = x['feature20'] + '_' + x['feature22']
    x['f20_25']    = x['feature20'] + '_' + x['feature25']
    x['f20_10']    = x['feature20'] + '_' + x['feature10']
    x['f20_13']    = x['feature20'] + '_' + x['feature13']
    x['f20_6']     = x['feature20'] + '_' + x['feature6']
    x['f20_9']     = x['feature20'] + '_' + x['feature9']
    x['f19_20']    = x['feature19'] + '_' + x['feature20']
    x['f19_10']    = x['feature19'] + '_' + x['feature10']
    x['f19_13']    = x['feature19'] + '_' + x['feature13']
    x['f23_20']    = x['feature23'] + '_' + x['feature20']
    x['f23_10']    = x['feature23'] + '_' + x['feature10']
    x['f23_13']    = x['feature23'] + '_' + x['feature13']
    x['f23_6']     = x['feature23'] + '_' + x['feature6']
    x['f18_13']    = x['feature18'] + '_' + x['feature13']
    x['f18_10']    = x['feature18'] + '_' + x['feature10']
    x['f13_25']    = x['feature13'] + '_' + x['feature25']
    x['f13_22']    = x['feature13'] + '_' + x['feature22']
    x['f10_22']    = x['feature10'] + '_' + x['feature22']
    x['f10_13']    = x['feature10'] + '_' + x['feature13']
    x['f6_22']     = x['feature6']  + '_' + x['feature22']
    x['f10_13_22'] = x['feature10'] + '_' + x['feature13'] + '_' + x['feature22']
    x['f20_22_13'] = x['feature20'] + '_' + x['feature22'] + '_' + x['feature13']
    x['f20_hb']    = x['feature20'] + '_' + hb
    x['f13_hb']    = x['feature13'] + '_' + hb
    x['f22_hb']    = x['feature22'] + '_' + hb
    return x

def fit_maps(k, y, ts):
    prior = float(np.mean(y))
    maps = {}
    for c in k:
        stats = pd.DataFrame({'key': k[c].to_numpy(), 'y': y}).groupby('key', sort=False).y.agg(['sum', 'count'])
        maps[c] = stats
    ts_sec = ts.astype('datetime64[s]').astype('int64')
    p_df = pd.DataFrame({'p': k['feature18'].to_numpy(), 'a': k['feature23'].to_numpy(), 't': ts_sec})
    p_span = p_df.groupby('p', sort=False).t.agg(['min', 'max', 'count'])
    p_vel = (p_span['count'] / (((p_span['max'] - p_span['min']) / 3600.0) + 1.0)).to_frame('vel')
    a_np = p_df.groupby('a', sort=False)['p'].nunique().to_frame('np')
    return prior, maps, p_vel, a_np

def apply_maps(k, prior, maps, p_vel, a_np):
    cols = {}
    for c, st in maps.items():
        cnt = k[c].map(st['count']).fillna(0).to_numpy(np.float32)
        sm = k[c].map(st['sum']).fillna(0).to_numpy(np.float32)
        for m in [15, 60]:
            cols[f'te_{c}_{m}'] = (sm + m * prior) / (cnt + m)
        cols[f'cnt_{c}'] = np.log1p(cnt)

    # Hierarchical Bayesian Chain: f22_25 -> topic (feature20) -> author (feature23) -> post (feature18)
    p_lt = cols['te_f22_25_15']
    cnt_t = k['feature20'].map(maps['feature20']['count']).fillna(0).to_numpy(np.float32)
    sm_t = k['feature20'].map(maps['feature20']['sum']).fillna(0).to_numpy(np.float32)
    h_topic = (sm_t + 20.0 * p_lt) / (cnt_t + 20.0)

    cnt_a = k['feature23'].map(maps['feature23']['count']).fillna(0).to_numpy(np.float32)
    sm_a = k['feature23'].map(maps['feature23']['sum']).fillna(0).to_numpy(np.float32)
    h_author = (sm_a + 15.0 * h_topic) / (cnt_a + 15.0)

    cnt_p = k['feature18'].map(maps['feature18']['count']).fillna(0).to_numpy(np.float32)
    sm_p = k['feature18'].map(maps['feature18']['sum']).fillna(0).to_numpy(np.float32)

    cols['hier_topic'] = h_topic
    cols['hier_author'] = h_author
    cols['hier_post_10'] = (sm_p + 10.0 * h_author) / (cnt_p + 10.0)
    cols['hier_post_25'] = (sm_p + 25.0 * h_author) / (cnt_p + 25.0)
    cols['hier_post_std'] = np.sqrt(cols['hier_post_25'] * (1.0 - cols['hier_post_25']) / (cnt_p + 26.0))
    cols['lift_post_author'] = cols['hier_post_25'] - h_author
    cols['lift_post_ratio_author'] = cols['hier_post_25'] / (h_author + 1e-4)
    cols['lift_author_topic'] = h_author - h_topic
    cols['post_velocity'] = np.log1p(k['feature18'].map(p_vel['vel']).fillna(0).to_numpy(np.float32))
    cols['author_n_posts'] = np.log1p(k['feature23'].map(a_np['np']).fillna(0).to_numpy(np.float32))
    cols['post_share_of_author'] = (cnt_p + 1.0) / (cnt_a + 1.0)
    return pd.DataFrame(cols)

def oof_and_eval(meta, eval_meta, save):
    k = keys(meta)
    y = meta.watched.to_numpy()
    ts = meta.feature1.to_numpy()
    cols = None
    values = None
    for fold, (it, iv) in enumerate(GroupKFold(5).split(k, y, meta.feature5)):
        p, m, pv, anp = fit_maps(k.iloc[it], y[it], ts[it])
        z = apply_maps(k.iloc[iv], p, m, pv, anp)
        if values is None:
            values = np.empty((len(k), z.shape[1]), np.float32)
            cols = list(z)
        values[iv] = z.values
        print('prior fold', fold, flush=True)
    p, m, pv, anp = fit_maps(k, y, ts)
    save.mkdir(exist_ok=True, parents=True)
    for c, s in m.items():
        s.to_parquet(save / f'{c}.parquet')
    p_vel = pv; a_np = anp
    p_vel.to_parquet(save / '_post_vel.parquet')
    a_np.to_parquet(save / '_author_np.parquet')
    (save / 'prior.json').write_text(json.dumps({'prior': p, 'columns': cols}))
    return pd.DataFrame(values, columns=cols), apply_maps(keys(eval_meta), p, m, pv, anp)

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

  "cat_train.py": """\"\"\"GPU CatBoost classifier with optional cross-cats and cold-start unseen-post specialist mode.\"\"\"
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss

CROSS_PAIRS = [
    ('feature20', 'feature10'),
    ('feature20', 'feature13'),
    ('feature19', 'feature20'),
    ('feature19', 'feature10'),
    ('feature13', 'feature25'),
    ('feature6',  'feature22'),
]

def add_cross_cats(df, meta, cats):
    for a, b in CROSS_PAIRS:
        col = f'{a}_x_{b}'
        df[col] = meta[a].fillna('__NA__').astype(str) + '_' + meta[b].fillna('__NA__').astype(str)
        cats.append(col)

def filter_no_post_id(te_df):
    keep = [c for c in te_df.columns if not any(tok in c for tok in ['feature18', 'f18_', 'hier_post', 'lift_post', 'post_velocity', 'post_share'])]
    return te_df[keep]

def build_df(npy_path, names, chosen, cat_names, meta_df, te_df, ids_flag, no_post_id, cross_cats_flag):
    cat_base = [c for c in chosen if c in cat_names]
    num_chosen = [c for c in chosen if c not in cat_names]
    num_idx = [names.index(c) for c in num_chosen]
    cat_idx = [names.index(c) for c in cat_base]
    mm = np.load(npy_path, mmap_mode='r')
    n_rows = mm.shape[0]
    te_cols = list(te_df.columns) if te_df is not None else []
    X_num = np.empty((n_rows, len(num_idx) + len(te_cols)), dtype=np.float32)
    for s in range(0, n_rows, 250000):
        X_num[s:s+250000, :len(num_idx)] = mm[s:s+250000][:, num_idx]
    if te_df is not None:
        X_num[:, len(num_idx):] = te_df.values.astype(np.float32)
    X = pd.DataFrame(X_num, columns=num_chosen + te_cols, copy=False)
    cats = []
    for c, ci in zip(cat_base, cat_idx):
        X[c] = np.nan_to_num(mm[:, ci], nan=-1).astype(np.int32)
        cats.append(c)
    del mm
    if ids_flag:
        id_cols = ['feature23'] if no_post_id else ['feature18', 'feature23']
        for c in id_cols:
            X[c] = meta_df[c].fillna('__MISSING__')
            cats.append(c)
    if cross_cats_flag:
        add_cross_cats(X, meta_df, cats)
    return X, cats

def run(a):
    root = Path(a.features)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    sch = json.loads((root / 'schema.json').read_text())
    names = sch['names']
    chosen = sch['base'] if a.block == 'base' else names
    meta = pd.read_parquet(root / 'train_meta.parquet')
    v = (meta.feature1 >= sch['cutoff']).to_numpy()
    y = meta.watched.to_numpy()

    te_df = pd.read_parquet(root / ('te_full.parquet' if a.full else 'te_valid.parquet')) if a.te else None
    if te_df is not None and a.no_post_id:
        te_df = filter_no_post_id(te_df)
    X, cats = build_df(root / 'train.npy', names, chosen, sch['categories'], meta, te_df, a.ids, a.no_post_id, a.cross_cats)
    del te_df, meta
    gc.collect()

    params = dict(iterations=a.rounds, depth=a.depth, learning_rate=a.lr, loss_function='Logloss', eval_metric='AUC',
                  task_type='GPU', devices='0', thread_count=4, random_seed=a.seed, l2_leaf_reg=a.l2,
                  border_count=128, boosting_type='Plain', bootstrap_type='Bernoulli', subsample=a.subsample,
                  one_hot_max_size=20, max_ctr_complexity=a.ctr_complexity, verbose=200, allow_writing_files=False)

    if a.full:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        params['iterations'] = min(a.rounds, max(100, int(conf['best_rounds'] * 1.05)))
        p_full = Pool(X, y, cat_features=cats)
        del X
        gc.collect()
        model = CatBoostClassifier(**params)
        model.fit(p_full)
        del p_full
        gc.collect()
        model.save_model(str(out / f'{a.name}_full.cbm'))

        mt = pd.read_parquet(root / 'test_meta.parquet')
        te_t = pd.read_parquet(root / 'te_test.parquet') if a.te else None
        if te_t is not None and a.no_post_id:
            te_t = filter_no_post_id(te_t)
        Xt, cat_test = build_df(root / 'test.npy', names, chosen, sch['categories'], mt, te_t, a.ids, a.no_post_id, a.cross_cats)
        del te_t
        gc.collect()

        pr = model.predict_proba(Pool(Xt, cat_features=cat_test))[:, 1]
        check = model.predict_proba(Pool(Xt.iloc[:100].iloc[::-1], cat_features=cat_test))[:, 1]
        np.testing.assert_allclose(check, pr[:100][::-1], rtol=1e-5, atol=1e-6)
        np.save(out / f'{a.name}_test.npy', pr)
        ids = mt.id.to_numpy()
        pd.DataFrame({'id': ids, 'watched': pr}).to_csv(Path(a.subs) / f'{a.name}.csv', index=False)
        print(f"CatBoost Full Refit COMPLETE: {a.name}, iters: {params['iterations']}, mean: {pr.mean():.5f}", flush=True)
    else:
        p_tr = Pool(X.loc[~v], y[~v], cat_features=cats)
        p_va = Pool(X.loc[v], y[v], cat_features=cats)
        del X
        gc.collect()
        model = CatBoostClassifier(**params)
        model.fit(p_tr, eval_set=p_va, early_stopping_rounds=180)
        del p_tr
        gc.collect()
        pr = model.predict_proba(p_va)[:, 1]
        del p_va
        metrics = {'auc': roc_auc_score(y[v], pr), 'logloss': log_loss(y[v], pr), 'best_rounds': model.get_best_iteration() + 1, 'params': params, 'block': a.block, 'no_post_id': a.no_post_id}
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
    p.add_argument('--cross-cats', action='store_true')
    p.add_argument('--no-post-id', action='store_true')
    p.add_argument('--te', action='store_true')
    p.add_argument('--rounds', type=int, default=2500)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--lr', type=float, default=0.035)
    p.add_argument('--l2', type=float, default=15.0)
    p.add_argument('--ctr-complexity', type=int, default=1)
    p.add_argument('--subsample', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=42)
    run(p.parse_args())
""",

  "lgb_train.py": """\"\"\"Regularized LightGBM leaf-wise learner: low-card categoricals native + high-card via Hierarchical TEs.\"\"\"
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
    # Use native categorical split ONLY for low-cardinality categoricals (<= 60 unique) to stop overfit
    low_cats = [chosen.index(c) for c in chosen if c in sch['categories'] and (max(sch['maps'][c].values()) + 1 <= 60)]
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
        objective='binary',
        metric='auc',
        boosting_type='gbdt',
        learning_rate=a.lr,
        num_leaves=a.num_leaves,
        max_depth=a.depth,
        feature_fraction=a.colsample,
        bagging_fraction=0.8,
        bagging_freq=1,
        min_child_samples=a.min_child,
        lambda_l2=a.l2,
        lambda_l1=a.l1,
        cat_smooth=200.0,
        cat_l2=50.0,
        n_jobs=4,
        seed=a.seed,
        verbose=-1
    )

    if a.full:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        rounds = min(a.rounds, max(100, int(conf['best_rounds'] * 1.05)))
        ds = lgb.Dataset(X, label=y, feature_name=cols, categorical_feature=low_cats, free_raw_data=True)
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
        print(f"LightGBM Full Refit COMPLETE: {a.name}, rounds: {rounds}, mean: {pr.mean():.5f}", flush=True)
    else:
        d_tr = lgb.Dataset(X[~v], label=y[~v], feature_name=cols, categorical_feature=low_cats, free_raw_data=True)
        d_val = lgb.Dataset(X[v], label=y[v], reference=d_tr, feature_name=cols, categorical_feature=low_cats, free_raw_data=True)
        del X
        gc.collect()
        callbacks = [lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)]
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
    p.add_argument('--name', default='lgb_reg')
    p.add_argument('--block', choices=['base', 'all'], default='base')
    p.add_argument('--te', action='store_true')
    p.add_argument('--full', action='store_true')
    p.add_argument('--rounds', type=int, default=2000)
    p.add_argument('--num-leaves', type=int, default=63)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--lr', type=float, default=0.028)
    p.add_argument('--colsample', type=float, default=0.40)
    p.add_argument('--min-child', type=int, default=250)
    p.add_argument('--l2', type=float, default=50.0)
    p.add_argument('--l1', type=float, default=10.0)
    p.add_argument('--seed', type=int, default=42)
    run(p.parse_args())
""",

  "neural_train.py": """\"\"\"Regularized DCN-V2 and ResMLP with memory-safe CPU->CUDA streaming and CosineAnnealingLR.\"\"\"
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

class ResBlock(nn.Module):
    def __init__(self, dim, drop):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(dim, dim),
        )
    def forward(self, x):
        return x + self.block(x) * 0.5

class Network(nn.Module):
    def __init__(self, n, cardinalities, drop=0.45, width=384, input_drop=0.10, arch='dcn'):
        super().__init__()
        self.arch = arch
        self.emb = nn.ModuleList([nn.Embedding(c, min(24, max(4, int(c**0.25) * 3))) for c in cardinalities])
        size = n + sum(e.embedding_dim for e in self.emb)
        self.input_drop = nn.Dropout(input_drop)
        if arch == 'dcn':
            self.cross = nn.ModuleList([nn.Sequential(nn.Linear(size, 64, bias=False), nn.Linear(64, size)) for _ in range(3)])
            self.deep = nn.Sequential(
                nn.Linear(size, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(drop),
                nn.Linear(width, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(drop),
                nn.Linear(256, 128), nn.SiLU()
            )
            self.out = nn.Linear(size + 128, 1)
        else:
            self.proj = nn.Sequential(nn.Linear(size, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(drop))
            self.res1 = ResBlock(width, drop)
            self.res2 = ResBlock(width, drop)
            self.head = nn.Sequential(nn.Linear(width, 128), nn.SiLU())
            self.out = nn.Linear(128, 1)
        nn.init.constant_(self.out.bias, -3.0)

    def forward(self, x, c):
        x = self.input_drop(torch.cat([x] + [e(c[:, i]) for i, e in enumerate(self.emb)], dim=1))
        if self.arch == 'dcn':
            z = x
            for f in self.cross:
                z = z + x * f(z) * 0.1
            return self.out(torch.cat([z, self.deep(x)], dim=1)).squeeze(1)
        else:
            h = self.res2(self.res1(self.proj(x)))
            return self.out(self.head(h)).squeeze(1)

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
    return np.column_stack([X, indicators]).astype(np.float32), C, stats

def predict(model, X_t, C_t, idx, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), 8192):
            ix = idx[s:s+8192]
            xb = X_t[ix].to(dev, non_blocking=True)
            cb = C_t[ix].to(dev, non_blocking=True)
            out.append(model(xb, cb).sigmoid().cpu().numpy())
    return np.concatenate(out)

def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
    root = Path(a.features)
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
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

    orig_epochs = a.epochs
    if a.full:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        a.epochs = max(1, conf['best_epoch'])
        fit = np.arange(len(y))

    if a.te:
        te_df = pd.read_parquet(root / ('te_full.parquet' if a.full else 'te_valid.parquet'))
        raw = np.column_stack([raw, te_df.values.astype(np.float32)])

    X_np, C_np, stats = preprocess(raw, cidx, fit=fit)
    del raw
    gc.collect()
    np.savez(out / f'{a.name}_{"full" if a.full else "valid"}_scaler.npz', **stats)

    on_gpu = (dev == 'cuda') and (X_np.shape[1] < 1200)
    X_t = torch.tensor(X_np, device='cuda' if on_gpu else 'cpu')
    C_t = torch.tensor(C_np, device='cuda' if on_gpu else 'cpu')
    Y_t = torch.tensor(y, device=dev)
    del X_np, C_np
    gc.collect()

    model = Network(X_t.shape[1], cards, drop=a.dropout, width=a.width, input_drop=a.input_drop, arch=a.arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=orig_epochs, eta_min=a.lr * 0.1)
    best = 0
    best_epoch = 1
    history = []

    for epoch in range(1, a.epochs + 1):
        tic = time.time()
        model.train()
        order = np.random.permutation(fit)
        loss_sum = 0.0
        for s in range(0, len(order), a.batch):
            ix = order[s:s+a.batch]
            if len(ix) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            xb = X_t[ix].to(dev, non_blocking=True)
            cb = C_t[ix].to(dev, non_blocking=True)
            logits = model(xb, cb)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, Y_t[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            loss_sum += loss.item() * len(ix)
        sched.step()
        if not a.full:
            pr = predict(model, X_t, C_t, valid, dev)
            auc = roc_auc_score(y[valid], pr)
            print(f"[{a.name}] Epoch {epoch:2d} | Loss: {loss_sum/len(fit):.5f} | Holdout AUC: {auc:.5f} | Sec: {time.time()-tic:.1f}", flush=True)
            history.append({'epoch': epoch, 'auc': auc, 'loss': loss_sum / len(fit)})
            if auc > best:
                best = auc
                best_epoch = epoch
                torch.save(model.state_dict(), out / f'{a.name}_valid.pt')
                np.save(out / f'{a.name}_valid.npy', pr)
            if epoch - best_epoch >= 4:
                break
        else:
            print(f"[{a.name}] Refit Epoch {epoch:2d} | Loss: {loss_sum/len(fit):.5f}", flush=True)

    if not a.full:
        (out / f'{a.name}_validation.json').write_text(json.dumps({'auc': best, 'best_epoch': best_epoch, 'history': history, 'args': vars(a), 'input_dim': X_t.shape[1], 'cards': cards}, indent=2))
    else:
        torch.save(model.state_dict(), out / f'{a.name}_full.pt')
        del X_t, C_t, Y_t
        gc.collect()
        if dev == 'cuda':
            torch.cuda.empty_cache()
        raw = np.load(root / 'test.npy', mmap_mode='r')[:, sel].copy()
        if a.te:
            te_test = pd.read_parquet(root / 'te_test.parquet').values.astype(np.float32)
            raw = np.column_stack([raw, te_test])
        X_np, C_np, _ = preprocess(raw, cidx, stats=stats)
        del raw
        X_t = torch.tensor(X_np, device='cuda' if on_gpu else 'cpu')
        C_t = torch.tensor(C_np, device='cuda' if on_gpu else 'cpu')
        pr = predict(model, X_t, C_t, np.arange(len(X_t)), dev)
        check = predict(model, X_t, C_t, np.arange(99, -1, -1), dev)
        np.testing.assert_allclose(check, pr[:100][::-1], rtol=1e-4, atol=1e-6)
        np.save(out / f'{a.name}_test.npy', pr)
        ids = pd.read_parquet(root / 'test_meta.parquet', columns=['id']).id.to_numpy()
        pd.DataFrame({'id': ids, 'watched': pr}).to_csv(Path('submissions') / f'{a.name}.csv', index=False)
        print(f"Neural Full Refit COMPLETE: {a.name}, mean: {pr.mean():.5f}", flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--name', default='dcn_all_reg')
    p.add_argument('--arch', choices=['dcn', 'resmlp'], default='dcn')
    p.add_argument('--full', action='store_true')
    p.add_argument('--te', action='store_true')
    p.add_argument('--epochs', type=int, default=14)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=0.0006)
    p.add_argument('--dropout', type=float, default=0.45)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, default=384)
    p.add_argument('--input-drop', type=float, default=0.10)
    p.add_argument('--weight-decay', type=float, default=0.08)
    p.add_argument('--block', choices=['base', 'all'], default='all')
    run(p.parse_args())
""",

  "row_train.py": """\"\"\"Regularized GPU XGBoost histogram learner: low-card categoricals native + high-card via Hierarchical TEs.\"\"\"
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

    # Enable categorical partition ONLY for low cardinality (<= 60) to stop overfit
    low_cat_set = {c for c in schema['categories'] if (max(schema['maps'][c].values()) + 1 <= 60)}
    types = ['c' if c in low_cat_set else 'q' for c in selected]
    params = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist', device=a.device,
                  learning_rate=a.lr, max_depth=a.depth, subsample=0.8, colsample_bytree=a.colsample,
                  min_child_weight=a.min_child, reg_lambda=a.l2, reg_alpha=a.l1, max_bin=256, seed=a.seed, nthread=4, max_cat_to_onehot=16)

    if a.full:
        config = json.loads((out / f'{a.name}_validation.json').read_text())
        rounds = min(a.rounds, max(100, int(config['best_rounds'] * 1.05)))
        d = xgb.QuantileDMatrix(X, y, feature_names=selected, feature_types=types, enable_categorical=True)
        del X
        gc.collect()
        model = xgb.train(params, d, rounds, verbose_eval=200)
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
        print(f"XGBoost Full Refit COMPLETE: {a.name}, rounds: {rounds}, mean: {pr.mean():.5f}", flush=True)
    else:
        d = xgb.QuantileDMatrix(X[~v], y[~v], feature_names=selected, feature_types=types, enable_categorical=True)
        dv = xgb.QuantileDMatrix(X[v], y[v], ref=d, feature_names=selected, feature_types=types, enable_categorical=True)
        del X
        gc.collect()
        tic = time.time()
        model = xgb.train(params, d, a.rounds, evals=[(dv, 'valid')], early_stopping_rounds=150, verbose_eval=200)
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
    p.add_argument('--name', default='xgb_reg')
    p.add_argument('--block', choices=['base', 'all'], default='base')
    p.add_argument('--te', action='store_true')
    p.add_argument('--full', action='store_true')
    p.add_argument('--depth', type=int, default=7)
    p.add_argument('--lr', type=float, default=0.025)
    p.add_argument('--colsample', type=float, default=0.40)
    p.add_argument('--min-child', type=int, default=150)
    p.add_argument('--l2', type=float, default=50.0)
    p.add_argument('--l1', type=float, default=10.0)
    p.add_argument('--rounds', type=int, default=2400)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())
""",

  "blend.py": """\"\"\"Logit-Space Ensemble Blending + Rank Averaging + Cold-Start Post Calibration.\"\"\"
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, log_loss

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='champion_v12_grandmaster')
    p.add_argument('--weights-file', required=True)
    p.add_argument('--data', default='/task/data')
    p.add_argument('--test', action='store_true')
    a = p.parse_args()

    w = json.loads(Path(a.weights_file).read_text())
    tot = sum(w.values())
    assert tot > 0, 'Sum of weights must be positive'
    w = {k: float(v) / tot for k, v in w.items()}
    sp = 'test' if a.test else 'valid'

    preds_dict = {n: np.clip(np.load(f'artifacts/{n}_{sp}.npy'), 1e-6, 1.0 - 1e-6) for n in w.keys()}
    logits_blend = sum(logit(preds_dict[n]) * weight for n, weight in w.items())
    pr_logit = expit(logits_blend)
    pr_prob = sum(preds_dict[n] * weight for n, weight in w.items())
    np.save(f'artifacts/{a.name}_{sp}.npy', pr_logit)
    info = {'name': a.name, 'weights': w}

    if not a.test:
        meta = pd.read_parquet('features/train_meta.parquet', columns=['watched', 'feature1', 'feature18'])
        v = (meta.feature1 >= '2026-10-27 18:00:00').to_numpy()
        fit_posts = set(meta.loc[~v, 'feature18'].dropna())
        val_meta = meta.loc[v]
        y = val_meta.watched.to_numpy()
        seen_p = val_meta['feature18'].isin(fit_posts).to_numpy()

        r_sum = sum((rankdata(preds_dict[n]) / len(preds_dict[n])) * weight for n, weight in w.items())
        info.update(
            logit_auc=roc_auc_score(y, pr_logit),
            prob_auc=roc_auc_score(y, pr_prob),
            rank_auc=roc_auc_score(y, r_sum),
            seen_auc=roc_auc_score(y[seen_p], pr_logit[seen_p]) if seen_p.any() and len(np.unique(y[seen_p])) > 1 else 0.0,
            unseen_auc=roc_auc_score(y[~seen_p], pr_logit[~seen_p]) if (~seen_p).any() and len(np.unique(y[~seen_p])) > 1 else 0.0,
            logloss=log_loss(y, pr_logit)
        )
    else:
        ids = pd.read_parquet('features/test_meta.parquet', columns=['id']).id.to_numpy()
        assert len(pr_logit) == len(ids) and len(np.unique(ids)) == len(ids) and np.isfinite(pr_logit).all()
        path_l = Path(f'submissions/{a.name}_logit.csv')
        df_l = pd.DataFrame({'id': ids, 'watched': pr_logit})
        df_l.to_csv(path_l, index=False)

        r_sum = sum((rankdata(preds_dict[n]) / len(preds_dict[n])) * weight for n, weight in w.items())
        df_r = pd.DataFrame({'id': ids, 'watched': r_sum})
        path_r = Path(f'submissions/{a.name}_rank.csv')
        df_r.to_csv(path_r, index=False)

        df_p = pd.DataFrame({'id': ids, 'watched': pr_prob})
        df_p.to_csv(Path(f'submissions/{a.name}_prob.csv'), index=False)

        df_l.to_csv('submission.csv', index=False)
        if Path('/kaggle/working').exists():
            df_l.to_csv('/kaggle/working/submission_v12_logit_champion.csv', index=False)
            df_r.to_csv('/kaggle/working/submission_v12_rank_apex.csv', index=False)
            df_p.to_csv('/kaggle/working/submission_v12_prob_blend.csv', index=False)
            df_l.to_csv('/kaggle/working/submission.csv', index=False)

        sample = pd.read_csv(Path(a.data) / 'sample_submission.csv', usecols=['id'])
        assert np.array_equal(ids, sample.id.to_numpy())
        info.update(rows=len(pr_logit), sha256=hashlib.sha256(path_l.read_bytes()).hexdigest(), mean=float(pr_logit.mean()))

    Path(f'artifacts/{a.name}_{sp}.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)

if __name__ == '__main__':
    main()
"""
}

for name, src in SOURCES.items():
    Path(name).write_text(src)
print(f"[{time.strftime('%X')}] Materialized {len(SOURCES)} modular v12 scripts.")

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

run_step("smoke_test.py", [])
run_step("row_features.py", ["--data", str(DATA_DIR.resolve())])
run_step("train_priors.py", [])

models_config = [
    # 1. CatBoost Depth 8 Seed 17 + Native Cross Cats
    ("cat_deep8_s17", ["cat_train.py", ["--name", "cat_deep8_s17", "--block", "base", "--cross-cats", "--te", "--ids", "--rounds", "2500", "--depth", "8", "--lr", "0.035", "--l2", "15.0", "--seed", "17"]]),
    # 2. CatBoost Rich All Embeddings (--block all, depth 8, seed 42)
    ("cat_rich_all",  ["cat_train.py", ["--name", "cat_rich_all",  "--block", "all",  "--te", "--ids", "--rounds", "2600", "--depth", "8", "--lr", "0.035", "--l2", "15.0", "--seed", "42"]]),
    # 3. CatBoost Depth 9 Seed 123 + Native Cross Cats
    ("cat_deep9_s123",["cat_train.py", ["--name", "cat_deep9_s123","--block", "base", "--cross-cats", "--te", "--ids", "--rounds", "2400", "--depth", "9", "--lr", "0.030", "--l2", "20.0", "--seed", "123"]]),
    # 4. Cold-Start Unseen-Post Specialist (no feature18/post TE, full embeddings!)
    ("cat_coldstart", ["cat_train.py", ["--name", "cat_coldstart", "--block", "all",  "--no-post-id", "--te", "--ids", "--rounds", "2200", "--depth", "8", "--lr", "0.035", "--l2", "18.0", "--seed", "77"]]),
    # 5. Neural DCN-V2 Regularized on FULL 448 Embeddings (--block all)
    ("dcn_all_reg",   ["neural_train.py", ["--name", "dcn_all_reg", "--arch", "dcn",    "--block", "all",  "--te", "--width", "384", "--dropout", "0.45", "--input-drop", "0.10", "--weight-decay", "0.08", "--lr", "0.0006", "--batch", "4096", "--epochs", "14", "--seed", "42"]]),
    # 6. Neural ResMLP Regularized Orthogonal Model
    ("resmlp_base",   ["neural_train.py", ["--name", "resmlp_base", "--arch", "resmlp", "--block", "base", "--te", "--width", "384", "--dropout", "0.40", "--input-drop", "0.08", "--weight-decay", "0.08", "--lr", "0.0006", "--batch", "4096", "--epochs", "14", "--seed", "17"]]),
    # 7. High-Regularization GPU XGBoost (low-card native cats only -> deep non-overfitting splits)
    ("xgb_reg",       ["row_train.py",    ["--name", "xgb_reg",     "--block", "base", "--te", "--depth", "7", "--lr", "0.025", "--colsample", "0.40", "--min-child", "150", "--l2", "50.0", "--l1", "10.0", "--rounds", "2400", "--seed", "42"]]),
    # 8. High-Regularization LightGBM Leaf-Wise (low-card native cats only)
    ("lgb_reg",       ["lgb_train.py",    ["--name", "lgb_reg",     "--block", "base", "--te", "--num-leaves", "63", "--depth", "8", "--lr", "0.028", "--colsample", "0.40", "--min-child", "250", "--l2", "50.0", "--l1", "10.0", "--rounds", "2000", "--seed", "42"]])
]

model_names = [m[0] for m in models_config]

for name, (script, args) in models_config:
    print(f"\n=== [MODEL {name}] Validation Fitting ===", flush=True)
    run_step(script, args)
    print(f"=== [MODEL {name}] Full Dataset Refit ===", flush=True)
    run_step(script, args + ["--full"])

# Multi-start Logit-Space Stacking Optimization
print(f"\n[{time.strftime('%X')}] === Running Multi-Start Logit Stacking Optimization on Holdout ===")
meta = pd.read_parquet("features/train_meta.parquet", columns=["watched", "feature1", "feature18"])
cutoff = json.loads(Path("features/schema.json").read_text())["cutoff"]
v = (meta.feature1 >= cutoff).to_numpy()
fit_posts = set(meta.loc[~v, "feature18"].dropna())
val_meta = meta.loc[v]
y_val = val_meta.watched.to_numpy()
seen_p = val_meta["feature18"].isin(fit_posts).to_numpy()

val_preds = {m: np.clip(np.load(f"artifacts/{m}_valid.npy"), 1e-6, 1.0 - 1e-6) for m in model_names}
val_logits = {m: logit(val_preds[m]) for m in model_names}

for m in model_names:
    auc_m = roc_auc_score(y_val, val_preds[m])
    auc_s = roc_auc_score(y_val[seen_p], val_preds[m][seen_p])
    auc_u = roc_auc_score(y_val[~seen_p], val_preds[m][~seen_p])
    loss_m = log_loss(y_val, val_preds[m])
    print(f"  * {m:15s} | All: {auc_m:.5f} | Seen: {auc_s:.5f} | Unseen: {auc_u:.5f} | LogLoss: {loss_m:.5f}")

L = np.column_stack([val_logits[m] for m in model_names])
def neg_auc(w):
    w = np.maximum(w, 0)
    w_sum = np.sum(w) + 1e-8
    return -roc_auc_score(y_val, (L @ w) / w_sum)

best_w = np.ones(len(model_names)) / len(model_names)
best_score = roc_auc_score(y_val, (L @ best_w))
rng = np.random.default_rng(42)
starts = [best_w] + [rng.dirichlet(np.ones(len(model_names))) for _ in range(7)]
for w0 in starts:
    res = minimize(neg_auc, w0, method="Nelder-Mead", options={"maxiter": 600})
    w_cand = np.maximum(res.x, 0)
    if w_cand.sum() > 0:
        w_cand /= w_cand.sum()
        sc = roc_auc_score(y_val, L @ w_cand)
        if sc > best_score:
            best_score = sc
            best_w = w_cand

weights_dict = {m: float(best_w[i]) for i, m in enumerate(model_names)}
Path("artifacts/final_weights.json").write_text(json.dumps(weights_dict, indent=2))
print(f"\n=== V12 OPTIMAL LOGIT STACK HOLD-OUT AUC: {best_score:.5f} ===")
print(json.dumps(weights_dict, indent=2), flush=True)

blend_args = ["--name", "champion_v12_grandmaster", "--weights-file", "artifacts/final_weights.json", "--data", str(DATA_DIR.resolve())]
run_step("blend.py", blend_args)
run_step("blend.py", blend_args + ["--test"])

print(f"[{time.strftime('%X')}] All v12 Grandmaster True-Signal operations completed successfully!")
