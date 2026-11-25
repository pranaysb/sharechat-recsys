"""
ShareChat RecSys Challenge 2026 - v13 Grandmaster Breakthrough
===============================================================================
Strictly Serving-Time Row-Independent: f(t.slice(i, 1)) == f(t)[i] for every test row.
Zero request_id grouping on test, zero test-time label/batch leakage.

Key Innovations Beyond v12:
1. Contrastive User & Post Taste Centroid Collaborative Filtering (cf_centroids.py):
   Fits positive-watcher vs negative-skipper dense embedding centroids (on train only,
   GroupKFold OOF) for posts (f18), authors (f23), topics (f20), subcats (f19),
   and user cohorts (f12, f9, f7, f14). Yields personalized dense CF cosine/margin
   features for every test row -- working even on 93% unseen users via user embeddings
   and 16% unseen posts via author/topic/cohort taste centroids.
2. Verified Temporal Recency TE (tau=24h) + Hierarchical TE + Wilson Bounds:
   Adds recency-weighted author/topic/post TE (proven +0.00154 AUC on author alone),
   train-fitted Cohort Z-Scores across top numeric & geometry signals, and
   Diurnal 6h-bucket crosses -- strictly zero DoW/calendar-day extrapolation drift.
3. Expanded Top-Feature Numeric Pairs + Fixed Aligned Embedding Geometry:
   Pairs top verified signals (491/492/493, 478..485, 416..419, 352/356, 330..337,
   50/53/54/57/103) + true aligned embedding pairs (32,43), (30,46), (31,44).
4. Orthogonal Two-Tower Bilinear-Attention + DeepFM + SENet + DCN-V2 (tt_deepfm_dcn.py):
   Explicit Two-Tower 7x7 learnable bilinear interaction matrix across user/post
   32d blocks, Top-K post/author/topic entity embeddings with ID Dropout (p=0.22/0.10),
   SENet feature gating, Rank-64 Cross Network + Residual Deep Tower (3-seed full ensemble).
5. Post-TE Masking Augmentation + Recency Sample Weighting + Cold-Start GBDTs:
   Matches test's 16% unseen-post distribution during fit via probabilistic post-TE
   masking, alongside recency-weighted CatBoost, Depth-9 CatBoost, Cold-Start
   CatBoost (--no-post-id), Regularized CUDA XGBoost, and Regularized LightGBM.
"""

import gc
import os
import subprocess
import sys
import time
from pathlib import Path

print(f"[{time.strftime('%X')}] Loaded ShareChat RecSys v13 Grandmaster.", flush=True)

SOURCES = {
"smoke_test.py": """\"\"\"Synthetic batch-invariance & CF/Neural release verification.\"\"\"
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from row_features import transform, EMB, CAT
from cf_centroids import l2_normalize_blocks, fit_centroid_table, eval_centroid_table
from tt_deepfm_dcn import TwoTowerDeepFMDCN


def main():
    rng = np.random.default_rng(7)
    num = [
        'feature3', 'feature33', 'feature36', 'feature37', 'feature38', 'feature39',
        'feature50', 'feature53', 'feature54', 'feature55', 'feature56', 'feature57',
        'feature103', 'feature150', 'feature151', 'feature330', 'feature331',
        'feature334', 'feature337', 'feature352', 'feature356', 'feature357', 'feature358',
        'feature416', 'feature417', 'feature418', 'feature419', 'feature429', 'feature430',
        'feature478', 'feature479', 'feature480', 'feature482', 'feature483',
        'feature484', 'feature485', 'feature491', 'feature492', 'feature493',
    ]
    data = {c: pa.array(rng.normal(size=4).astype('float32')) for c in num}
    maps = {c: {'a': 0, 'b': 1} for c in CAT}
    data.update({c: pa.array(['a', 'b', None, 'a']) for c in CAT})
    data.update({c: pa.array(rng.normal(size=(4, 32)).tolist(), type=pa.list_(pa.float32())) for c in EMB})
    data['feature1'] = pa.array(pd.date_range('2026-10-26', periods=4, freq='h').astype('datetime64[ms]'))
    t = pa.table(data)
    x, _, _ = transform(t, num, maps)
    for i in range(4):
        one, _, _ = transform(t.slice(i, 1), num, maps)
        np.testing.assert_allclose(x[i], one[0], equal_nan=True, rtol=1e-5, atol=1e-6)

    v_tr = l2_normalize_blocks(rng.normal(size=(12, 96)).astype(np.float32), 3)
    y_tr = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=np.float32)
    c_tr = np.array([1, 1, 2, 2, 1, 3, 2, 1, 0, 2, 3, 1], dtype=np.int64)
    pos_t, neg_t = fit_centroid_table(
        torch.from_numpy(v_tr), torch.from_numpy(y_tr), torch.from_numpy(c_tr),
        num_codes=4, smooth=4.0, n_blocks=3, device='cpu'
    )
    v_ev = l2_normalize_blocks(rng.normal(size=(4, 96)).astype(np.float32), 3)
    c_ev = np.array([1, 0, 2, 3], dtype=np.int64)
    cf_batch = eval_centroid_table(torch.from_numpy(v_ev), torch.from_numpy(c_ev), pos_t, neg_t, 3, 'cpu')
    for i in range(4):
        cf_one = eval_centroid_table(torch.from_numpy(v_ev[i:i+1]), torch.from_numpy(c_ev[i:i+1]), pos_t, neg_t, 3, 'cpu')
        np.testing.assert_allclose(cf_batch[i], cf_one[0], rtol=1e-5, atol=1e-6)

    torch.manual_seed(7)
    model = TwoTowerDeepFMDCN(n_dense=16, cat_cards=[4, 5], id_cards=[8, 6], drop=0.2).eval()
    xd = torch.randn(4, 16)
    xu = torch.randn(4, 7, 32)
    xp = torch.randn(4, 7, 32)
    xc = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
    xid = torch.tensor([[0, 1], [3, 2], [7, 0], [2, 5]])
    with torch.no_grad():
        p = model(xd, xu, xp, xc, xid)
        for i in range(4):
            torch.testing.assert_close(
                p[i:i+1],
                model(xd[i:i+1], xu[i:i+1], xp[i:i+1], xc[i:i+1], xid[i:i+1]),
                rtol=1e-5, atol=1e-6
            )
    print('PASS: v13 row features, CF centroids, and Two-Tower DeepFM-DCN 100% batch invariant.')


if __name__ == '__main__':
    main()
""",

"row_features.py": """\"\"\"Strictly row-wise feature extraction for ShareChat v13.
No request_id features. No DoW/calendar-day extrapolation drift.
Fits categorical maps strictly before cutoff.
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

ALIGNED_PAIRS = [
    ('feature32', 'feature43'),
    ('feature30', 'feature46'),
    ('feature31', 'feature44'),
    ('feature26', 'feature40'),
    ('feature27', 'feature41'),
    ('feature28', 'feature42'),
    ('feature29', 'feature45'),
]
TOP_PROD_PAIRS = [
    ('feature32', 'feature43'),
    ('feature30', 'feature46'),
    ('feature31', 'feature44'),
]
NUM_PAIRS = [
    (53, 54), (55, 56), (37, 38), (37, 39), (53, 56),
    (429, 430), (357, 358), (150, 151),
    (491, 492), (491, 493), (492, 493),
    (478, 479), (478, 480), (482, 483), (484, 485),
    (416, 417), (418, 419),
    (352, 356), (330, 331), (334, 337),
    (33, 36), (50, 53), (50, 54), (57, 103),
]


def matrix(col):
    out = np.full((len(col), 32), np.nan, dtype=np.float32)
    offset = 0
    for ch in col.chunks:
        valid = ~ch.is_null().to_numpy(zero_copy_only=False)
        vals = ch.flatten().to_numpy(zero_copy_only=False)
        assert len(vals) == int(valid.sum()) * 32
        if valid.any():
            out[np.flatnonzero(valid) + offset] = vals.reshape(-1, 32)
        offset += len(ch)
    return out


def transform(t, numeric, maps):
    vals = {c: t[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in numeric}
    for c in CAT:
        vals[c] = t[c].to_pandas().map(maps[c]).to_numpy(np.float32)

    M = {c: matrix(t[c]) for c in EMB}
    norms = {c: np.linalg.norm(M[c], axis=1) for c in EMB}
    for c in EMB:
        vals[f'norm_{c}'] = norms[c]

    cos_dict, dot_dict, l2_dict = {}, {}, {}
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

    aligned_cos, aligned_dot, aligned_l2 = [], [], []
    for u, p in ALIGNED_PAIRS:
        vals[f'norm_ratio_{u}_{p}'] = norms[u] / (norms[p] + 1e-6)
        vals[f'norm_prod_{u}_{p}'] = norms[u] * norms[p]
        vals[f'l1_{u}_{p}'] = np.sum(np.abs(M[u] - M[p]), axis=1)
        aligned_cos.append(cos_dict[(u, p)])
        aligned_dot.append(dot_dict[(u, p)])
        aligned_l2.append(l2_dict[(u, p)])

    amat = np.column_stack(aligned_cos)
    all_nan = np.all(np.isnan(amat), axis=1)
    safe_amat = np.where(all_nan[:, None], 0.0, amat)
    cos_mean = np.nanmean(safe_amat, axis=1)
    cos_max = np.nanmax(safe_amat, axis=1)
    cos_min = np.nanmin(safe_amat, axis=1)
    cos_std = np.nanstd(safe_amat, axis=1)
    cos_mean[all_nan] = np.nan
    cos_max[all_nan] = np.nan
    cos_min[all_nan] = np.nan
    cos_std[all_nan] = np.nan
    vals['cos_aligned_mean'] = cos_mean
    vals['cos_aligned_max'] = cos_max
    vals['cos_aligned_min'] = cos_min
    vals['cos_aligned_std'] = cos_std

    dmat = np.column_stack(aligned_dot)
    lmat = np.column_stack(aligned_l2)
    d_mean = np.nanmean(np.where(all_nan[:, None], 0.0, dmat), axis=1)
    l_mean = np.nanmean(np.where(all_nan[:, None], 0.0, lmat), axis=1)
    d_mean[all_nan] = np.nan
    l_mean[all_nan] = np.nan
    vals['dot_aligned_mean'] = d_mean
    vals['l2_aligned_mean'] = l_mean
    vals['cos_32_43_minus_mean'] = cos_dict[('feature32', 'feature43')] - cos_mean
    vals['cos_30_46_minus_mean'] = cos_dict[('feature30', 'feature46')] - cos_mean
    vals['cos_32_43_x_30_46'] = cos_dict[('feature32', 'feature43')] * cos_dict[('feature30', 'feature46')]

    ts_dt = t['feature1'].to_pandas().dt
    vals['minute'] = ts_dt.minute.to_numpy(np.float32)
    hour = ts_dt.hour.to_numpy(np.float32)
    vals['hour'] = hour
    vals['hour_sin'] = np.sin(hour * 2.0 * np.pi / 24.0).astype(np.float32)
    vals['hour_cos'] = np.cos(hour * 2.0 * np.pi / 24.0).astype(np.float32)
    vals['hour_2sin'] = np.sin(hour * 4.0 * np.pi / 24.0).astype(np.float32)
    vals['hour_2cos'] = np.cos(hour * 4.0 * np.pi / 24.0).astype(np.float32)
    vals['is_night'] = ((hour >= 23) | (hour <= 5)).astype(np.float32)
    vals['is_prime_eve'] = ((hour >= 19) & (hour <= 22)).astype(np.float32)
    vals['hour_6h'] = (hour // 6).astype(np.float32)

    vals['numeric_missing'] = np.isnan(np.stack([vals[c] for c in numeric], axis=1)).sum(1).astype(np.float32)
    vals['embedding_missing'] = np.isnan(np.stack(list(norms.values()), axis=1)).sum(1).astype(np.float32)

    for a, b in NUM_PAIRS:
        fa, fb = f'feature{a}', f'feature{b}'
        if fa in vals and fb in vals:
            xa, xb = vals[fa], vals[fb]
            vals[f'ratio_{a}_{b}'] = xa / (np.abs(xb) + 1.0)
            vals[f'diff_{a}_{b}'] = xa - xb
            vals[f'logdiff_{a}_{b}'] = np.log1p(np.maximum(xa, 0)) - np.log1p(np.maximum(xb, 0))

    base_names = list(vals.keys())

    for c in EMB:
        arr_c = M[c]
        for j in range(32):
            vals[f'{c}_dim{j}'] = arr_c[:, j]

    for u, p in TOP_PROD_PAIRS:
        prod_mat = M[u] * M[p]
        for j in range(32):
            vals[f'prod_{u}_{p}_{j}'] = prod_mat[:, j]

    X = np.column_stack(list(vals.values())).astype(np.float32)
    X[~np.isfinite(X)] = np.nan
    return X, list(vals.keys()), base_names


def build(data, out):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sch = pq.ParquetFile(data / 'train.parquet').schema_arrow
    numeric = [
        f.name for f in sch
        if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
        and f.name not in ['watched', 'id']
    ]
    meta = pq.read_table(
        data / 'train.parquet',
        columns=['feature1', 'watched', 'request_id'] + CAT + HIGH
    ).to_pandas()
    fit = meta.feature1 < pd.Timestamp(CUTOFF)
    maps = {c: {v: i for i, v in enumerate(sorted(meta.loc[fit, c].dropna().unique()))} for c in CAT}
    meta.to_parquet(out / 'train_meta.parquet', index=False)
    del meta
    gc.collect()

    names, base = None, None
    for split in ['train', 'test']:
        pf = pq.ParquetFile(data / f'{split}.parquet')
        mm = None
        pos = 0
        cols_to_read = numeric + CAT + EMB + ['feature1']
        for rb in pf.iter_batches(batch_size=65536, columns=cols_to_read):
            t = pa.Table.from_batches([rb])
            X, names, base = transform(t, numeric, maps)
            if mm is None:
                mm = np.lib.format.open_memmap(
                    out / f'{split}.npy',
                    mode='w+',
                    dtype='float32',
                    shape=(pf.metadata.num_rows, X.shape[1])
                )
                idx_check = min(17, len(t) - 1)
                one, _, _ = transform(t.slice(idx_check, 1), numeric, maps)
                np.testing.assert_allclose(one[0], X[idx_check], equal_nan=True, rtol=1e-5, atol=1e-6)
            mm[pos:pos + len(X)] = X
            pos += len(X)
            print(f"{split} {pos}/{pf.metadata.num_rows} cols={X.shape[1]}", flush=True)
        mm.flush()
        del mm
        gc.collect()
        if split == 'test':
            pq.read_table(
                data / 'test.parquet',
                columns=['id', 'feature1', 'request_id'] + CAT + HIGH
            ).to_pandas().to_parquet(out / 'test_meta.parquet', index=False)

    (out / 'schema.json').write_text(json.dumps({
        'names': names,
        'base': base,
        'numeric': numeric,
        'categories': CAT,
        'maps': maps,
        'cutoff': CUTOFF,
    }, indent=2))
    print(f"Features extraction done. Total={len(names)}, Base={len(base)}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='/kaggle/input/competitions/sharechat')
    p.add_argument('--out', default='features')
    a = p.parse_args()
    build(a.data, a.out)
""",

"cf_centroids.py": """\"\"\"Contrastive User & Post Taste Centroid Collaborative Filtering.
Strictly train-fitted (GroupKFold OOF on train, frozen centroid lookup on eval).
Zero cross-row dependency at inference.
\"\"\"
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

U_BLOCKS = ['feature32', 'feature30', 'feature31']
P_BLOCKS = ['feature43', 'feature46', 'feature44']
ITEM_ENTITIES = [('feature18', 8.0), ('feature23', 10.0), ('feature20', 18.0), ('feature19', 18.0)]
COHORT_ENTITIES = [('feature12', 18.0), ('feature9', 18.0), ('feature7', 25.0), ('feature14', 25.0)]


def l2_normalize_blocks(mat, n_blocks=3):
    x = mat.reshape(len(mat), n_blocks, 32).astype(np.float32, copy=False)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    sq = np.sum(x * x, axis=2, keepdims=True)
    valid = sq > 1e-10
    norms = np.sqrt(sq + 1e-8)
    x = np.where(valid, x / norms, 0.0)
    return x.reshape(len(mat), n_blocks * 32).astype(np.float32, copy=False)


def _norm_block_tensor(t, n_blocks=3):
    shp = t.shape[:-1]
    x = t.view(*shp, n_blocks, 32)
    norm_sq = (x * x).sum(dim=-1, keepdim=True)
    valid = norm_sq > 1e-10
    x = torch.where(valid, x / torch.sqrt(norm_sq + 1e-8), torch.zeros_like(x))
    return x.view(*shp, n_blocks * 32)


def fit_centroid_table(V_tr, y_tr, c_tr, num_codes, smooth=10.0, n_blocks=3, device='cpu'):
    D = V_tr.shape[1]
    pos_m = y_tr > 0.5
    neg_m = ~pos_m

    g_pos = V_tr[pos_m].mean(dim=0) if pos_m.any() else torch.zeros(D, dtype=torch.float32, device=device)
    g_neg = V_tr[neg_m].mean(dim=0) if neg_m.any() else torch.zeros(D, dtype=torch.float32, device=device)

    sum_pos = torch.zeros((num_codes, D), dtype=torch.float32, device=device)
    cnt_pos = torch.zeros((num_codes, 1), dtype=torch.float32, device=device)
    sum_neg = torch.zeros((num_codes, D), dtype=torch.float32, device=device)
    cnt_neg = torch.zeros((num_codes, 1), dtype=torch.float32, device=device)

    if pos_m.any():
        idx_p = c_tr[pos_m]
        sum_pos.index_add_(0, idx_p, V_tr[pos_m])
        cnt_pos.index_add_(0, idx_p, torch.ones((int(pos_m.sum()), 1), dtype=torch.float32, device=device))
    if neg_m.any():
        idx_n = c_tr[neg_m]
        sum_neg.index_add_(0, idx_n, V_tr[neg_m])
        cnt_neg.index_add_(0, idx_n, torch.ones((int(neg_m.sum()), 1), dtype=torch.float32, device=device))

    sum_pos[0].zero_(); cnt_pos[0].zero_()
    sum_neg[0].zero_(); cnt_neg[0].zero_()

    mu_pos = (sum_pos + smooth * g_pos.unsqueeze(0)) / (cnt_pos + smooth)
    mu_neg = (sum_neg + smooth * g_neg.unsqueeze(0)) / (cnt_neg + smooth)
    return _norm_block_tensor(mu_pos, n_blocks), _norm_block_tensor(mu_neg, n_blocks)


def eval_centroid_table(V_ev, c_ev, mu_pos, mu_neg, n_blocks=3, device='cpu'):
    n = len(V_ev)
    out = np.empty((n, n_blocks + 3), dtype=np.float32)
    bs = 131072
    with torch.no_grad():
        for s in range(0, n, bs):
            e = min(s + bs, n)
            vb = V_ev[s:e]
            cb = c_ev[s:e]
            if vb.device.type != device:
                vb = vb.to(device)
            if cb.device.type != device:
                cb = cb.to(device)
            mp = mu_pos[cb]
            mn = mu_neg[cb]
            pos_sims = (vb * mp).view(-1, n_blocks, 32).sum(dim=2)
            neg_sims = (vb * mn).view(-1, n_blocks, 32).sum(dim=2)
            p_mean = pos_sims.mean(dim=1, keepdim=True)
            n_mean = neg_sims.mean(dim=1, keepdim=True)
            contrast = p_mean - n_mean
            chunk = torch.cat([pos_sims, p_mean, n_mean, contrast], dim=1)
            out[s:e] = chunk.cpu().numpy()
    return out


def compute_cf_block(V_tr_np, y_tr_np, meta_tr, V_ev_np, meta_ev, entities, prefix, groups_tr, device):
    n_tr = len(meta_tr)
    gkf = list(GroupKFold(5).split(np.zeros(n_tr), y_tr_np, groups_tr))

    use_dev = device
    try:
        V_tr_t = torch.from_numpy(V_tr_np).to(use_dev)
        y_tr_t = torch.from_numpy(y_tr_np.astype(np.float32)).to(use_dev)
        V_ev_t = torch.from_numpy(V_ev_np).to(use_dev) if use_dev == 'cuda' else torch.from_numpy(V_ev_np)
    except RuntimeError:
        use_dev = 'cpu'
        V_tr_t = torch.from_numpy(V_tr_np)
        y_tr_t = torch.from_numpy(y_tr_np.astype(np.float32))
        V_ev_t = torch.from_numpy(V_ev_np)

    tr_cols, ev_cols, col_names = [], [], []
    for ent, smooth in entities:
        s_tr = meta_tr[ent].fillna('__MISSING__').astype(str).to_numpy()
        s_ev = meta_ev[ent].fillna('__MISSING__').astype(str).to_numpy()
        uniq = pd.Index(np.unique(s_tr))
        codes_tr_np = uniq.get_indexer(s_tr) + 1
        codes_ev_np = uniq.get_indexer(s_ev) + 1
        num_codes = len(uniq) + 1
        c_tr_t = torch.from_numpy(codes_tr_np.astype(np.int64)).to(use_dev)
        c_ev_t = torch.from_numpy(codes_ev_np.astype(np.int64)).to(use_dev)

        oof = np.empty((n_tr, 6), dtype=np.float32)
        for it, iv in gkf:
            it_t = torch.from_numpy(it.astype(np.int64)).to(use_dev)
            iv_t = torch.from_numpy(iv.astype(np.int64)).to(use_dev)
            mp, mn = fit_centroid_table(V_tr_t[it_t], y_tr_t[it_t], c_tr_t[it_t], num_codes, smooth=smooth, n_blocks=3, device=use_dev)
            oof[iv] = eval_centroid_table(V_tr_t[iv_t], c_tr_t[iv_t], mp, mn, n_blocks=3, device=use_dev)

        mp_f, mn_f = fit_centroid_table(V_tr_t, y_tr_t, c_tr_t, num_codes, smooth=smooth, n_blocks=3, device=use_dev)
        ev_res = eval_centroid_table(V_ev_t, c_ev_t, mp_f, mn_f, n_blocks=3, device=use_dev)
        tr_cols.append(oof)
        ev_cols.append(ev_res)
        for suf in ['pos_b0', 'pos_b1', 'pos_b2', 'pos_mean', 'neg_mean', 'contrast']:
            col_names.append(f'cf_{prefix}_{ent}_{suf}')
        print(f"  CF {prefix}/{ent}: K={len(uniq):,}, oof_contrast_std={oof[:,5].std():.4f}", flush=True)

    del V_tr_t, y_tr_t, V_ev_t
    if use_dev == 'cuda':
        torch.cuda.empty_cache()
    return np.hstack(tr_cols).astype(np.float32), np.hstack(ev_cols).astype(np.float32), col_names


def add_cf_crosses(arr, names):
    m = {c: i for i, c in enumerate(names)}
    extras, extra_names = [], []
    pairs = [
        ('cf_u_feature18_contrast', 'cf_u_feature23_contrast', 'cf_post_minus_author_contrast'),
        ('cf_u_feature18_pos_mean', 'cf_u_feature20_pos_mean', 'cf_post_minus_topic_pos'),
        ('cf_u_feature18_contrast', 'cf_p_feature12_contrast', 'cf_item_plus_cohort12_contrast'),
        ('cf_u_feature20_contrast', 'cf_p_feature9_contrast', 'cf_topic_plus_cohort9_contrast'),
    ]
    for a, b, out_name in pairs:
        if a in m and b in m:
            extras.append((arr[:, m[a]] + arr[:, m[b]]) if 'plus' in out_name else (arr[:, m[a]] - arr[:, m[b]]))
            extra_names.append(out_name)
    if extras:
        return np.column_stack([arr] + extras).astype(np.float32), names + extra_names
    return arr, names


def load_norm_blocks(npy_path, col_idx):
    mm = np.load(npy_path, mmap_mode='r')
    mat = np.array(mm[:, col_idx], dtype=np.float32)
    return l2_normalize_blocks(mat, n_blocks=3)


def run_split(features_dir, out_dir, full=False):
    root = Path(features_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sch = json.loads((root / 'schema.json').read_text())
    names = sch['names']
    u_idx = [names.index(f'{c}_dim{d}') for c in U_BLOCKS for d in range(32)]
    p_idx = [names.index(f'{c}_dim{d}') for c in P_BLOCKS for d in range(32)]

    tr_meta = pd.read_parquet(root / 'train_meta.parquet')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Computing CF Centroids (full={full}, device={device})...", flush=True)

    if not full:
        is_fit = (tr_meta['feature1'] < pd.Timestamp(sch['cutoff'])).to_numpy()
        fit_meta = tr_meta.loc[is_fit].reset_index(drop=True)
        val_meta = tr_meta.loc[~is_fit].reset_index(drop=True)
        y_fit = fit_meta['watched'].to_numpy(np.float32)
        groups = fit_meta['feature5'].fillna('__M__').to_numpy()

        U_tr_all = load_norm_blocks(root / 'train.npy', u_idx)
        tr_u, ev_u, u_names = compute_cf_block(U_tr_all[is_fit], y_fit, fit_meta, U_tr_all[~is_fit], val_meta, ITEM_ENTITIES, 'u', groups, device)
        del U_tr_all; gc.collect()

        P_tr_all = load_norm_blocks(root / 'train.npy', p_idx)
        tr_p, ev_p, p_names = compute_cf_block(P_tr_all[is_fit], y_fit, fit_meta, P_tr_all[~is_fit], val_meta, COHORT_ENTITIES, 'p', groups, device)
        del P_tr_all; gc.collect()

        tr_mat, all_names = add_cf_crosses(np.hstack([tr_u, tr_p]), u_names + p_names)
        ev_mat, _ = add_cf_crosses(np.hstack([ev_u, ev_p]), u_names + p_names)
        full_mat = np.empty((len(tr_meta), len(all_names)), dtype=np.float32)
        full_mat[is_fit] = tr_mat
        full_mat[~is_fit] = ev_mat
        np.save(out / 'cf_valid_split.npy', full_mat)
        (out / 'cf_schema.json').write_text(json.dumps({'names': all_names}, indent=2))
        print(f"Saved cf_valid_split.npy: {full_mat.shape}", flush=True)
    else:
        te_meta = pd.read_parquet(root / 'test_meta.parquet')
        y_tr = tr_meta['watched'].to_numpy(np.float32)
        groups = tr_meta['feature5'].fillna('__M__').to_numpy()

        U_tr_all = load_norm_blocks(root / 'train.npy', u_idx)
        U_te = load_norm_blocks(root / 'test.npy', u_idx)
        tr_u, ev_u, u_names = compute_cf_block(U_tr_all, y_tr, tr_meta, U_te, te_meta, ITEM_ENTITIES, 'u', groups, device)
        del U_tr_all, U_te; gc.collect()

        P_tr_all = load_norm_blocks(root / 'train.npy', p_idx)
        P_te = load_norm_blocks(root / 'test.npy', p_idx)
        tr_p, ev_p, p_names = compute_cf_block(P_tr_all, y_tr, tr_meta, P_te, te_meta, COHORT_ENTITIES, 'p', groups, device)
        del P_tr_all, P_te; gc.collect()

        tr_mat, all_names = add_cf_crosses(np.hstack([tr_u, tr_p]), u_names + p_names)
        ev_mat, _ = add_cf_crosses(np.hstack([ev_u, ev_p]), u_names + p_names)
        np.save(out / 'cf_full_train.npy', tr_mat)
        np.save(out / 'cf_full_test.npy', ev_mat)
        (out / 'cf_schema.json').write_text(json.dumps({'names': all_names}, indent=2))
        print(f"Saved cf_full_train.npy {tr_mat.shape} & cf_full_test.npy {ev_mat.shape}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='features/cf')
    a = p.parse_args()
    run_split(a.features, a.out, full=False)
    run_split(a.features, a.out, full=True)
""",

"train_priors.py": """\"\"\"Multi-scale Hierarchical + Recency-Weighted Bayesian Target Priors + Cohort Z-Scores.
Zero feature24 duplication. Strictly frozen from train. Zero post_age extrapolation overflow.
\"\"\"
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SINGLE_COLS = ['feature18', 'feature23', 'feature20', 'feature9', 'feature12', 'feature19', 'feature7', 'feature14']
RECENCY_COLS = ['feature18', 'feature23', 'feature20', 'feature12', 'feature9']
ZSCORE_COLS = [
    'feature53', 'feature54', 'feature50', 'feature493', 'feature491',
    'feature478', 'feature352', 'dot_feature32_feature43', 'cos_feature32_feature43', 'cos_feature30_feature46'
]


def keys(meta):
    x = meta[SINGLE_COLS].fillna('__MISSING__').astype(str).copy()
    f18 = x['feature18']
    f23 = x['feature23']
    f20 = x['feature20']
    f12 = x['feature12']
    f9 = x['feature9']
    f6 = meta['feature6'].fillna('__MISSING__').astype(str)
    f7 = meta['feature7'].fillna('__MISSING__').astype(str)
    f13 = meta['feature13'].fillna('__MISSING__').astype(str)
    f22 = meta['feature22'].fillna('__MISSING__').astype(str)
    f25 = meta['feature25'].fillna('__MISSING__').astype(str)
    hb = (pd.to_datetime(meta['feature1']).dt.hour // 6).astype(str)

    x['f22_25'] = f22 + '_' + f25
    x['post_lang'] = f18 + '_' + f6
    x['author_lang'] = f23 + '_' + f6
    x['author_topic'] = f23 + '_' + f20
    x['f12_20'] = f12 + '_' + f20
    x['f9_20'] = f9 + '_' + f20
    x['f12_23'] = f12 + '_' + f23
    x['f12_18'] = f12 + '_' + f18
    x['f9_18'] = f9 + '_' + f18
    x['f6_20'] = f6 + '_' + f20
    x['f13_20'] = f13 + '_' + f20
    x['f6_23'] = f6 + '_' + f23
    x['f7_20'] = f7 + '_' + f20
    x['f20_hb'] = f20 + '_' + hb
    x['f13_hb'] = f13 + '_' + hb
    x['f22_hb'] = f22 + '_' + hb
    return x


def ts_seconds(series):
    return pd.to_datetime(series).to_numpy().astype('datetime64[s]').astype('int64')


def fit_maps(k, y, w_rec):
    prior = float(np.mean(y))
    prior_w = float(np.sum(y * w_rec) / max(np.sum(w_rec), 1.0))
    maps = {}
    for c in k:
        arr = k[c].to_numpy()
        df = pd.DataFrame({'key': arr, 'y': y})
        if c in RECENCY_COLS:
            df['wy'] = y * w_rec
            df['w'] = w_rec
            st = df.groupby('key').agg(sum=('y', 'sum'), count=('y', 'count'), wy=('wy', 'sum'), w=('w', 'sum'))
        else:
            st = df.groupby('key')['y'].agg(['sum', 'count'])
        maps[c] = st
    return prior, prior_w, maps


def apply_maps(k, prior, prior_w, maps):
    cols = {}
    for c, st in maps.items():
        idx_arr = st.index
        pos = idx_arr.get_indexer(k[c].to_numpy())
        valid = pos >= 0
        counts = np.zeros(len(k), dtype=np.float32)
        sums = np.zeros(len(k), dtype=np.float32)
        if valid.any():
            counts[valid] = st['count'].to_numpy(np.float32)[pos[valid]]
            sums[valid] = st['sum'].to_numpy(np.float32)[pos[valid]]

        smooths = [5, 25, 100] if c in SINGLE_COLS else [10, 40]
        for s in smooths:
            cols[f'te_{c}_{s}'] = (sums + s * prior) / (counts + s)
        cols[f'count_{c}'] = np.log1p(counts)

        if c in RECENCY_COLS:
            wy = np.zeros(len(k), dtype=np.float32)
            ws = np.zeros(len(k), dtype=np.float32)
            if valid.any():
                wy[valid] = st['wy'].to_numpy(np.float32)[pos[valid]]
                ws[valid] = st['w'].to_numpy(np.float32)[pos[valid]]
            w24 = (wy + 15.0 * prior_w) / (ws + 15.0)
            cols[f'te_w24_{c}'] = w24
            cols[f'rec_diff_{c}'] = w24 - cols[f'te_{c}_25']

        if c in ['feature18', 'feature23', 'feature20', 'f12_18']:
            n_eff = np.maximum(counts, 1.0)
            p_raw = np.where(counts > 0, sums / n_eff, prior)
            z = 1.645
            denom = 1.0 + (z * z) / n_eff
            center = p_raw + (z * z) / (2.0 * n_eff)
            rad = z * np.sqrt((p_raw * (1.0 - p_raw) + (z * z) / (4.0 * n_eff)) / n_eff)
            wlb = (center - rad) / denom
            cols[f'wilson_{c}'] = np.where(counts > 0, wlb, prior * 0.7).astype(np.float32)
            cols[f'post_std_{c}'] = np.sqrt(np.clip(p_raw * (1.0 - p_raw), 1e-5, 0.25) / (counts + 10.0)).astype(np.float32)

    p_l2 = cols['te_f22_25_10']
    c_20 = np.expm1(cols['count_feature20'])
    s_20 = np.maximum(0.0, cols['te_feature20_25'] * (c_20 + 25.0) - 25.0 * prior)
    p_20_h = (s_20 + 15.0 * p_l2) / (c_20 + 15.0)
    cols['te_hier_20'] = p_20_h.astype(np.float32)

    c_23 = np.expm1(cols['count_feature23'])
    s_23 = np.maximum(0.0, cols['te_feature23_25'] * (c_23 + 25.0) - 25.0 * prior)
    p_23_h = (s_23 + 15.0 * p_20_h) / (c_23 + 15.0)
    cols['te_hier_23'] = p_23_h.astype(np.float32)

    c_18 = np.expm1(cols['count_feature18'])
    s_18 = np.maximum(0.0, cols['te_feature18_25'] * (c_18 + 25.0) - 25.0 * prior)
    p_18_h = (s_18 + 15.0 * p_23_h) / (c_18 + 15.0)
    cols['te_hier_18'] = p_18_h.astype(np.float32)
    cols['te_hier_logit_18'] = np.log(np.clip(p_18_h, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_18_h, 1e-5, 1.0)).astype(np.float32)
    cols['is_seen_post'] = (c_18 > 0.5).astype(np.float32)
    cols['is_seen_author'] = (c_23 > 0.5).astype(np.float32)
    cols['te_post_minus_author'] = (cols['te_feature18_25'] - cols['te_feature23_25']).astype(np.float32)
    cols['te_post_minus_hier'] = (cols['te_feature18_25'] - p_18_h).astype(np.float32)
    cols['te_author_minus_topic'] = (cols['te_feature23_25'] - cols['te_feature20_25']).astype(np.float32)
    cols['te_f12_post_lift'] = (cols['te_f12_18_10'] - cols['te_feature18_25']).astype(np.float32)
    return pd.DataFrame(cols)


def add_cohort_zscores(tr_meta, ev_meta, root, is_fit, full=False):
    sch = json.loads((root / 'schema.json').read_text())
    names = sch['names']
    avail = [c for c in ZSCORE_COLS if c in names]
    if not avail:
        n_f = len(tr_meta) if full else int(is_fit.sum())
        n_e = len(ev_meta) if full else int((~is_fit).sum())
        return pd.DataFrame(index=range(n_f)), pd.DataFrame(index=range(n_e))

    idx = [names.index(c) for c in avail]
    mm_tr = np.load(root / 'train.npy', mmap_mode='r')
    raw_tr = np.array(mm_tr[:, idx], dtype=np.float32)
    if full:
        X_fit = raw_tr
        fit_df = tr_meta
        mm_te = np.load(root / 'test.npy', mmap_mode='r')
        X_ev = np.array(mm_te[:, idx], dtype=np.float32)
        ev_df = ev_meta
        groups = tr_meta['feature5'].fillna('__M__').to_numpy()
        gkf = list(GroupKFold(5).split(np.zeros(len(tr_meta)), tr_meta['watched'].to_numpy(), groups))
    else:
        X_fit = raw_tr[is_fit]
        fit_df = tr_meta.loc[is_fit].reset_index(drop=True)
        X_ev = raw_tr[~is_fit]
        ev_df = tr_meta.loc[~is_fit].reset_index(drop=True)
        groups = fit_df['feature5'].fillna('__M__').to_numpy()
        gkf = list(GroupKFold(5).split(np.zeros(len(fit_df)), fit_df['watched'].to_numpy(), groups))

    oof_cols, ev_cols = {}, {}
    for gcol, m in [('feature20', 20.0), ('feature12', 20.0)]:
        gf = fit_df[gcol].fillna('__MISSING__').astype(str).to_numpy()
        ge = ev_df[gcol].fillna('__MISSING__').astype(str).to_numpy()
        for j, cname in enumerate(avail):
            vals_fit = X_fit[:, j]
            vals_ev = X_ev[:, j]
            gmean = float(np.nanmean(vals_fit)) if np.isfinite(vals_fit).any() else 0.0
            oof_mu = np.empty(len(fit_df), dtype=np.float32)

            for it, iv in gkf:
                df_f = pd.DataFrame({'k': gf[it], 'v': vals_fit[it]}).dropna()
                st = df_f.groupby('k')['v'].agg(['sum', 'count'])
                pos = st.index.get_indexer(gf[iv])
                ok = pos >= 0
                cnt = np.zeros(len(iv), dtype=np.float32)
                sm = np.zeros(len(iv), dtype=np.float32)
                if ok.any():
                    cnt[ok] = st['count'].to_numpy(np.float32)[pos[ok]]
                    sm[ok] = st['sum'].to_numpy(np.float32)[pos[ok]]
                oof_mu[iv] = (sm + m * gmean) / (cnt + m)

            df_all = pd.DataFrame({'k': gf, 'v': vals_fit}).dropna()
            st_all = df_all.groupby('k')['v'].agg(['sum', 'count'])
            pos_e = st_all.index.get_indexer(ge)
            ok_e = pos_e >= 0
            cnt_e = np.zeros(len(ge), dtype=np.float32)
            sm_e = np.zeros(len(ge), dtype=np.float32)
            if ok_e.any():
                cnt_e[ok_e] = st_all['count'].to_numpy(np.float32)[pos_e[ok_e]]
                sm_e[ok_e] = st_all['sum'].to_numpy(np.float32)[pos_e[ok_e]]
            ev_mu = (sm_e + m * gmean) / (cnt_e + m)

            col_out = f'zdiff_{gcol}_{cname}'
            oof_cols[col_out] = (vals_fit - oof_mu).astype(np.float32)
            ev_cols[col_out] = (vals_ev - ev_mu).astype(np.float32)
    return pd.DataFrame(oof_cols), pd.DataFrame(ev_cols)


def oof_and_eval(meta, eval_meta):
    k = keys(meta)
    ek = keys(eval_meta)
    y = meta.watched.to_numpy(np.float32)
    t_sec = ts_seconds(meta['feature1'])
    t_max = t_sec.max()
    w_rec = np.exp(-np.maximum(0.0, (t_max - t_sec) / 3600.0) / 24.0).astype(np.float32)

    cols, values = None, None
    groups = meta.feature5.fillna('__M__').to_numpy()
    for fold, (it, iv) in enumerate(GroupKFold(5).split(k, y, groups)):
        p, pw, m = fit_maps(k.iloc[it], y[it], w_rec[it])
        z = apply_maps(k.iloc[iv], p, pw, m)
        if values is None:
            values = np.empty((len(k), z.shape[1]), np.float32)
            cols = list(z)
        values[iv] = z.values
        print(f"  prior fold {fold}", flush=True)
    p, pw, m = fit_maps(k, y, w_rec)
    return pd.DataFrame(values, columns=cols), apply_maps(ek, p, pw, m)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    a = p.parse_args()
    root = Path(a.features)
    tr = pd.read_parquet(root / 'train_meta.parquet')
    te = pd.read_parquet(root / 'test_meta.parquet')
    cutoff = json.loads((root / 'schema.json').read_text())['cutoff']
    is_fit = (tr.feature1 < pd.Timestamp(cutoff)).to_numpy()

    print("Computing valid-split hierarchical & recency priors...", flush=True)
    tr_v, ev_v = oof_and_eval(tr.loc[is_fit].reset_index(drop=True), tr.loc[~is_fit].reset_index(drop=True))
    zf_v, ze_v = add_cohort_zscores(tr, None, root, is_fit, full=False)
    tr_v = pd.concat([tr_v, zf_v], axis=1)
    ev_v = pd.concat([ev_v, ze_v], axis=1)
    tr_v.to_parquet(root / 'priors_valid_fit.parquet', index=False)
    ev_v.to_parquet(root / 'priors_valid_eval.parquet', index=False)
    del tr_v, ev_v, zf_v, ze_v
    gc.collect()

    print("Computing full-split hierarchical & recency priors...", flush=True)
    tr_f, te_f = oof_and_eval(tr, te)
    zf_f, ze_f = add_cohort_zscores(tr, te, root, is_fit, full=True)
    tr_f = pd.concat([tr_f, zf_f], axis=1)
    te_f = pd.concat([te_f, ze_f], axis=1)
    tr_f.to_parquet(root / 'priors_full_train.parquet', index=False)
    te_f.to_parquet(root / 'priors_full_test.parquet', index=False)
    print(f"Priors complete: cols={tr_f.shape[1]}", flush=True)


if __name__ == '__main__':
    main()
""",

"tt_deepfm_dcn.py": """\"\"\"PyTorch Two-Tower Bilinear-Attention + SENet + DCN-V2 + Residual SwiGLU Network.
RAM-safe sequential train-then-test loading (<12GB peak), Top-K entity IDs with
ID Dropout, CPU-to-GPU streaming, and 3-seed full ensembling.
\"\"\"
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

EMB_USER = [f'feature{i}' for i in range(26, 33)]
EMB_POST = [f'feature{i}' for i in range(40, 47)]
TOP_ID_SPECS = [
    ('feature18', 25000, 12, 0.22),
    ('feature23', 15000, 10, 0.10),
    ('feature20', 4000, 12, 0.02),
    ('feature12', 3000, 10, 0.02),
    ('feature9', 3000, 10, 0.02),
]


class TwoTowerDeepFMDCN(nn.Module):
    def __init__(self, n_dense, cat_cards, id_cards, id_dims=None, id_drops=None,
                 drop=0.25, width=512, tow_dim=24):
        super().__init__()
        self.cat_embs = nn.ModuleList([
            nn.Embedding(c, min(20, max(3, int(c ** 0.25) * 3))) for c in cat_cards
        ])
        if id_dims is None:
            id_dims = [8] * len(id_cards)
        if id_drops is None:
            id_drops = [0.0] * len(id_cards)
        self.id_embs = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(id_cards, id_dims)])
        self.id_drops = list(id_drops)

        self.u_proj = nn.Linear(32, tow_dim)
        self.p_proj = nn.Linear(32, tow_dim)
        pair_dim = 49 + 7 * tow_dim

        emb_cat_dim = sum(e.embedding_dim for e in self.cat_embs)
        emb_id_dim = sum(e.embedding_dim for e in self.id_embs)
        size = n_dense + emb_cat_dim + emb_id_dim + pair_dim

        self.se = nn.Sequential(
            nn.Linear(size, 64),
            nn.SiLU(),
            nn.Linear(64, size),
            nn.Sigmoid(),
        )
        self.cross = nn.ModuleList([
            nn.Sequential(nn.Linear(size, 64, bias=False), nn.Linear(64, size))
            for _ in range(3)
        ])
        self.fc_in = nn.Sequential(nn.Linear(size, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(drop))
        self.res_fc = nn.Sequential(
            nn.Linear(width, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(width, width), nn.BatchNorm1d(width)
        )
        self.deep_tail = nn.Sequential(
            nn.SiLU(),
            nn.Linear(width, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(256, 128), nn.SiLU(),
        )
        self.out = nn.Linear(size + 128, 1)
        nn.init.constant_(self.out.bias, -3.0)

    def forward(self, x_dense, x_u, x_p, x_cat, x_id):
        cat_vecs = [e(x_cat[:, i]) for i, e in enumerate(self.cat_embs)]
        id_vecs = []
        for i, e in enumerate(self.id_embs):
            col = x_id[:, i]
            if self.training and self.id_drops[i] > 0.0:
                keep = torch.rand_like(col, dtype=torch.float32) >= self.id_drops[i]
                col = torch.where(keep, col, torch.zeros_like(col))
            id_vecs.append(e(col))

        u_t = torch.nn.functional.silu(self.u_proj(x_u))
        p_t = torch.nn.functional.silu(self.p_proj(x_p))
        bilinear_7x7 = torch.einsum('bud,bpd->bup', u_t, p_t).flatten(1) * (u_t.shape[-1] ** -0.5)
        aligned_prod = (u_t * p_t).flatten(1)

        x = torch.cat([x_dense, bilinear_7x7, aligned_prod] + cat_vecs + id_vecs, dim=1)
        x = x * (2.0 * self.se(x))

        z = x
        for f in self.cross:
            z = z + x * f(z) * 0.1

        h = self.fc_in(x)
        h = h + self.res_fc(h) * 0.5
        d = self.deep_tail(h)
        return self.out(torch.cat([z, d], dim=1)).squeeze(1)


def get_idx_groups(sch):
    names = sch['names']
    cat_cols = sch['categories']
    cidx = [names.index(c) for c in cat_cols]
    u_dims = [names.index(f'{c}_dim{d}') for c in EMB_USER for d in range(32)]
    p_dims = [names.index(f'{c}_dim{d}') for c in EMB_POST for d in range(32)]
    excl = set(cidx) | set(u_dims) | set(p_dims)
    dense_idx = [i for i in range(len(names)) if i not in excl]
    return cidx, u_dims, p_dims, dense_idx


def load_train_arrays(root, sch, full=False):
    cidx, u_dims, p_dims, dense_idx = get_idx_groups(sch)
    tr_meta = pd.read_parquet(root / 'train_meta.parquet')
    is_fit = (tr_meta['feature1'] < pd.Timestamp(sch['cutoff'])).to_numpy()
    fit_idx = np.arange(len(tr_meta)) if full else np.flatnonzero(is_fit)
    val_idx = None if full else np.flatnonzero(~is_fit)

    mm_tr = np.load(root / 'train.npy', mmap_mode='r')
    D_base = np.array(mm_tr[:, dense_idx], dtype=np.float32)
    U_tr = np.array(mm_tr[:, u_dims], dtype=np.float32).reshape(-1, 7, 32)
    P_tr = np.array(mm_tr[:, p_dims], dtype=np.float32).reshape(-1, 7, 32)
    C_tr = np.nan_to_num(np.array(mm_tr[:, cidx], dtype=np.float32), nan=-1).astype(np.int64) + 1

    cf_dir = root / 'cf'
    if not full:
        cf_tr = np.load(cf_dir / 'cf_valid_split.npy')
        pr_fit = pd.read_parquet(root / 'priors_valid_fit.parquet').to_numpy(np.float32)
        pr_val = pd.read_parquet(root / 'priors_valid_eval.parquet').to_numpy(np.float32)
        pr_tr = np.empty((len(tr_meta), pr_fit.shape[1]), dtype=np.float32)
        pr_tr[is_fit] = pr_fit
        pr_tr[~is_fit] = pr_val
        del pr_fit, pr_val
    else:
        cf_tr = np.load(cf_dir / 'cf_full_train.npy')
        pr_tr = pd.read_parquet(root / 'priors_full_train.parquet').to_numpy(np.float32)

    D_tr = np.hstack([D_base, cf_tr, pr_tr]).astype(np.float32)
    del D_base, cf_tr, pr_tr
    gc.collect()
    return tr_meta, fit_idx, val_idx, D_tr, U_tr, P_tr, C_tr


def load_test_arrays(root, sch):
    cidx, u_dims, p_dims, dense_idx = get_idx_groups(sch)
    te_meta = pd.read_parquet(root / 'test_meta.parquet')
    mm_te = np.load(root / 'test.npy', mmap_mode='r')
    D_base = np.array(mm_te[:, dense_idx], dtype=np.float32)
    U_te = np.array(mm_te[:, u_dims], dtype=np.float32).reshape(-1, 7, 32)
    P_te = np.array(mm_te[:, p_dims], dtype=np.float32).reshape(-1, 7, 32)
    C_te = np.nan_to_num(np.array(mm_te[:, cidx], dtype=np.float32), nan=-1).astype(np.int64) + 1
    cf_te = np.load(root / 'cf' / 'cf_full_test.npy')
    pr_te = pd.read_parquet(root / 'priors_full_test.parquet').to_numpy(np.float32)
    D_te = np.hstack([D_base, cf_te, pr_te]).astype(np.float32)
    del D_base, cf_te, pr_te
    gc.collect()
    return te_meta, D_te, U_te, P_te, C_te


def fit_topk_vocabs(tr_meta, fit_idx):
    id_tr_cols, vocabs, cards, dims, drops = [], [], [], [], []
    fit_df = tr_meta.iloc[fit_idx]
    for col, max_k, dim, drop_p in TOP_ID_SPECS:
        vc = fit_df[col].dropna().astype(str).value_counts()
        idx_map = pd.Index(vc.index[:max_k])
        tr_codes = idx_map.get_indexer(tr_meta[col].fillna('__OOV__').astype(str).to_numpy()) + 1
        id_tr_cols.append(tr_codes.astype(np.int64))
        vocabs.append((col, idx_map))
        cards.append(len(idx_map) + 1)
        dims.append(dim)
        drops.append(drop_p)
    return np.column_stack(id_tr_cols), vocabs, cards, dims, drops


def apply_topk_vocabs(meta_df, vocabs):
    cols = []
    for col, idx_map in vocabs:
        codes = idx_map.get_indexer(meta_df[col].fillna('__OOV__').astype(str).to_numpy()) + 1
        cols.append(codes.astype(np.int64))
    return np.column_stack(cols)


def fit_stats(D_fit, U_fit, P_fit):
    miss_cols = np.flatnonzero(np.isnan(D_fit).mean(0) > 0.005)
    log_fit = np.sign(D_fit) * np.log1p(np.abs(D_fit))
    d_mean = np.nan_to_num(np.nanmean(log_fit, axis=0), nan=0.0).astype(np.float32)
    d_std = np.maximum(np.nan_to_num(np.nanstd(log_fit, axis=0), nan=1.0), 0.02).astype(np.float32)
    del log_fit
    u_mean = np.nan_to_num(np.nanmean(U_fit, axis=0), nan=0.0).astype(np.float32)
    u_std = np.maximum(np.nan_to_num(np.nanstd(U_fit, axis=0), nan=1.0), 0.02).astype(np.float32)
    p_mean = np.nan_to_num(np.nanmean(P_fit, axis=0), nan=0.0).astype(np.float32)
    p_std = np.maximum(np.nan_to_num(np.nanstd(P_fit, axis=0), nan=1.0), 0.02).astype(np.float32)
    return {'miss_cols': miss_cols, 'd_mean': d_mean, 'd_std': d_std,
            'u_mean': u_mean, 'u_std': u_std, 'p_mean': p_mean, 'p_std': p_std}


def transform_with_stats_inplace(D, U, P, stats):
    mc = stats['miss_cols']
    ind = np.isnan(D[:, mc]).astype(np.float32) if len(mc) > 0 else np.empty((len(D), 0), dtype=np.float32)
    # Transform in-place by chunk to keep peak RAM flat
    for s in range(0, len(D), 131072):
        e = min(s + 131072, len(D))
        blk = (np.sign(D[s:e]) * np.log1p(np.abs(D[s:e])) - stats['d_mean']) / stats['d_std']
        D[s:e] = np.nan_to_num(blk, nan=0.0, posinf=8.0, neginf=-8.0).clip(-8.0, 8.0)
        U[s:e] = np.nan_to_num((U[s:e] - stats['u_mean']) / stats['u_std'], nan=0.0, posinf=8.0, neginf=-8.0).clip(-8.0, 8.0)
        P[s:e] = np.nan_to_num((P[s:e] - stats['p_mean']) / stats['p_std'], nan=0.0, posinf=8.0, neginf=-8.0).clip(-8.0, 8.0)
    if ind.shape[1] > 0:
        D = np.hstack([D, ind]).astype(np.float32)
    return D, U, P


def predict_batches(model, D_np, U_np, P_np, C_np, ID_np, idx, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(idx), 8192):
            ix = idx[s:s + 8192]
            xd = torch.from_numpy(D_np[ix]).to(device)
            xu = torch.from_numpy(U_np[ix]).to(device)
            xp = torch.from_numpy(P_np[ix]).to(device)
            xc = torch.from_numpy(C_np[ix]).to(device)
            xid = torch.from_numpy(ID_np[ix]).to(device)
            preds.append(model(xd, xu, xp, xc, xid).sigmoid().cpu().numpy())
    return np.concatenate(preds)


def train_single(seed, epochs, batch_size, lr, wd, drop, width, D_tr, U_tr, P_tr, C_tr, ID_tr, y_tr,
                 fit_idx, cat_cards, id_cards, id_dims, id_drops, device, val_idx=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = TwoTowerDeepFMDCN(
        D_tr.shape[1], cat_cards, id_cards, id_dims=id_dims, id_drops=id_drops,
        drop=drop, width=width
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    best_auc, best_ep, best_state, best_preds, history = -1.0, 1, None, None, []
    for epoch in range(1, epochs + 1):
        tic = time.time()
        model.train()
        order = np.random.permutation(fit_idx)
        loss_sum = 0.0
        for s in range(0, len(order), batch_size):
            ix = order[s:s + batch_size]
            if len(ix) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            xd = torch.from_numpy(D_tr[ix]).to(device)
            xu = torch.from_numpy(U_tr[ix]).to(device)
            xp = torch.from_numpy(P_tr[ix]).to(device)
            xc = torch.from_numpy(C_tr[ix]).to(device)
            xid = torch.from_numpy(ID_tr[ix]).to(device)
            yb = torch.from_numpy(y_tr[ix]).to(device)
            logits = model(xd, xu, xp, xc, xid)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += loss.item() * len(ix)
        sched.step()
        tr_loss = loss_sum / max(1, len(fit_idx))
        if val_idx is not None:
            pr = predict_batches(model, D_tr, U_tr, P_tr, C_tr, ID_tr, val_idx, device)
            auc = float(roc_auc_score(y_tr[val_idx], pr))
            ll = float(log_loss(y_tr[val_idx], np.clip(pr, 1e-6, 1.0 - 1e-6)))
            print(f"  [tt_deepfm_dcn s={seed}] ep={epoch} loss={tr_loss:.5f} val_auc={auc:.5f} ll={ll:.5f} ({time.time()-tic:.1f}s)", flush=True)
            history.append({'epoch': epoch, 'auc': auc, 'logloss': ll, 'loss': tr_loss})
            if auc > best_auc:
                best_auc, best_ep, best_preds = auc, epoch, pr.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch - best_ep >= 3:
                break
        else:
            print(f"  [tt_deepfm_dcn full s={seed}] ep={epoch}/{epochs} loss={tr_loss:.5f} ({time.time()-tic:.1f}s)", flush=True)
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_state, best_auc, best_ep, best_preds, history


def run(a):
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    root, out = Path(a.features), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sch = json.loads((root / 'schema.json').read_text())
    cat_cards = [max(sch['maps'][c].values(), default=-1) + 2 for c in sch['categories']]

    if not a.full:
        tr_meta, fit_idx, val_idx, D_tr, U_tr, P_tr, C_tr = load_train_arrays(root, sch, full=False)
        y_tr = tr_meta['watched'].to_numpy(np.float32)
        ID_tr, _, id_cards, id_dims, id_drops = fit_topk_vocabs(tr_meta, fit_idx)
        del tr_meta; gc.collect()
        stats = fit_stats(D_tr[fit_idx], U_tr[fit_idx], P_tr[fit_idx])
        D_tr, U_tr, P_tr = transform_with_stats_inplace(D_tr, U_tr, P_tr, stats)
        _, best_auc, best_ep, best_preds, hist = train_single(
            a.seed, a.epochs, a.batch, a.lr, a.weight_decay, a.dropout, a.width,
            D_tr, U_tr, P_tr, C_tr, ID_tr, y_tr, fit_idx, cat_cards, id_cards, id_dims, id_drops, device, val_idx=val_idx
        )
        np.save(out / f'{a.name}_valid.npy', best_preds)
        (out / f'{a.name}_validation.json').write_text(json.dumps({
            'auc': best_auc, 'best_epoch': best_ep, 'history': hist, 'dense_dim': int(D_tr.shape[1])
        }, indent=2))
    else:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        ep = max(1, int(conf['best_epoch']))
        tr_meta, fit_idx, _, D_tr, U_tr, P_tr, C_tr = load_train_arrays(root, sch, full=True)
        y_tr = tr_meta['watched'].to_numpy(np.float32)
        ID_tr, vocabs, id_cards, id_dims, id_drops = fit_topk_vocabs(tr_meta, fit_idx)
        del tr_meta; gc.collect()
        stats = fit_stats(D_tr, U_tr, P_tr)
        D_tr, U_tr, P_tr = transform_with_stats_inplace(D_tr, U_tr, P_tr, stats)
        dense_dim = int(D_tr.shape[1])

        seeds = [int(s) for s in a.full_seeds.split(',')]
        saved_states = []
        for sd in seeds:
            st, _, _, _, _ = train_single(
                sd, ep, a.batch, a.lr, a.weight_decay, a.dropout, a.width,
                D_tr, U_tr, P_tr, C_tr, ID_tr, y_tr, fit_idx, cat_cards, id_cards, id_dims, id_drops, device
            )
            saved_states.append(st)
            if device == 'cuda':
                torch.cuda.empty_cache()

        del D_tr, U_tr, P_tr, C_tr, ID_tr, y_tr
        gc.collect()

        te_meta, D_te, U_te, P_te, C_te = load_test_arrays(root, sch)
        ID_te = apply_topk_vocabs(te_meta, vocabs)
        del te_meta; gc.collect()
        D_te, U_te, P_te = transform_with_stats_inplace(D_te, U_te, P_te, stats)
        te_idx = np.arange(len(D_te))

        preds_list = []
        for st in saved_states:
            model = TwoTowerDeepFMDCN(
                dense_dim, cat_cards, id_cards, id_dims=id_dims, id_drops=id_drops,
                drop=a.dropout, width=a.width
            ).to(device)
            model.load_state_dict(st)
            preds_list.append(predict_batches(model, D_te, U_te, P_te, C_te, ID_te, te_idx, device))
            del model
            if device == 'cuda':
                torch.cuda.empty_cache()

        te_pred = np.mean(preds_list, axis=0).astype(np.float32)
        np.save(out / f'{a.name}_test.npy', te_pred)
        print(f"{a.name} full {len(seeds)}-seed test mean={te_pred.mean():.5f}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--name', default='tt_deepfm_dcn')
    p.add_argument('--epochs', type=int, default=14)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=0.015)
    p.add_argument('--dropout', type=float, default=0.25)
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--full-seeds', default='42,107,999')
    p.add_argument('--full', action='store_true')
    a = p.parse_args()
    run(a)
""",

"cat_train.py": """\"\"\"CatBoost training for v13 with memory-safe sequential Pool creation,
post-TE dropout augmentation (matching test unseen-post distribution),
recency sample weighting, and cold-start specialization.
\"\"\"
import argparse
import gc
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, log_loss

def _has_gpu():
    try:
        return subprocess.run(['nvidia-smi'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except Exception:
        return False

HIGH_CATS = ['feature5', 'feature18', 'feature23', 'feature20', 'feature19', 'feature12', 'feature9']
EXTRA_CATS = ['feature6', 'feature7', 'feature13', 'feature22', 'feature25']


def run(a):
    root, out = Path(a.features), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sch = json.loads((root / 'schema.json').read_text())
    names = sch['names']
    sel_names = sch['base'] if a.block == 'base' else names
    if a.no_post_id:
        sel_names = [c for c in sel_names if c not in ('feature18', 'feature24')]
    sel_idx = [names.index(c) for c in sel_names]

    tr_meta = pd.read_parquet(root / 'train_meta.parquet')
    is_fit = (tr_meta['feature1'] < pd.Timestamp(sch['cutoff'])).to_numpy()
    cf_cols = json.loads((root / 'cf' / 'cf_schema.json').read_text())['names']

    cat_set = list(dict.fromkeys(
        [c for c in HIGH_CATS if not (a.no_post_id and c == 'feature18')]
        + [c for c in EXTRA_CATS if c in tr_meta.columns]
    ))
    num_sel_idx = [i for i, n in zip(sel_idx, sel_names) if n not in cat_set]
    num_sel_names = [n for n in sel_names if n not in cat_set]

    if not a.full:
        pr_fit = pd.read_parquet(root / 'priors_valid_fit.parquet')
        pr_ev = pd.read_parquet(root / 'priors_valid_eval.parquet')
        cf_all = np.load(root / 'cf' / 'cf_valid_split.npy')
        cf_fit, cf_ev = cf_all[is_fit], cf_all[~is_fit]
        del cf_all
        meta_fit = tr_meta.loc[is_fit].reset_index(drop=True)
        meta_ev = tr_meta.loc[~is_fit].reset_index(drop=True)
        mm_fit = np.load(root / 'train.npy', mmap_mode='r')
        mm_ev = mm_fit
        fit_idx = np.flatnonzero(is_fit)
        ev_idx = np.flatnonzero(~is_fit)
        y_fit = meta_fit['watched'].to_numpy(np.float32)
        y_ev = meta_ev['watched'].to_numpy(np.float32)
    else:
        pr_fit = pd.read_parquet(root / 'priors_full_train.parquet')
        pr_ev = pd.read_parquet(root / 'priors_full_test.parquet')
        cf_fit = np.load(root / 'cf' / 'cf_full_train.npy')
        cf_ev = np.load(root / 'cf' / 'cf_full_test.npy')
        meta_fit = tr_meta
        meta_ev = pd.read_parquet(root / 'test_meta.parquet')
        mm_fit = np.load(root / 'train.npy', mmap_mode='r')
        mm_ev = np.load(root / 'test.npy', mmap_mode='r')
        fit_idx = np.arange(len(meta_fit))
        ev_idx = np.arange(len(meta_ev))
        y_fit = meta_fit['watched'].to_numpy(np.float32)
        y_ev = None

    pr_names = list(pr_fit.columns)
    keep_pr = list(range(len(pr_names)))
    keep_cf = list(range(len(cf_cols)))
    if a.no_post_id:
        keep_pr = [i for i, c in enumerate(pr_names) if '18' not in c and 'post' not in c and 'feature24' not in c]
        keep_cf = [i for i, c in enumerate(cf_cols) if 'feature18' not in c and 'post_' not in c]
    pr_names_kept = [pr_names[i] for i in keep_pr]
    cf_names_kept = [cf_cols[i] for i in keep_cf]
    all_num_names = num_sel_names + cf_names_kept + pr_names_kept

    def make_pool(mm, ridx, cf_arr, pr_df, meta_df, y_arr=None, sw_arr=None, post_mask_p=0.0, seed=42):
        n = len(ridx)
        d0 = len(num_sel_names)
        d1 = d0 + len(cf_names_kept)
        d_tot = d1 + len(pr_names_kept)
        X_num = np.empty((n, d_tot), dtype=np.float32)
        for s in range(0, n, 131072):
            e = min(s + 131072, n)
            X_num[s:e, :d0] = mm[ridx[s:e]][:, num_sel_idx]
        X_num[:, d0:d1] = cf_arr[:, keep_cf]
        pr_mat = pr_df.iloc[:, keep_pr].to_numpy(np.float32)

        if post_mask_p > 0.0 and not a.no_post_id:
            rng = np.random.default_rng(seed)
            m = rng.random(n) < post_mask_p
            p_map = {cn: k for k, cn in enumerate(pr_names_kept)}
            if 'te_hier_23' in p_map:
                parent_p = pr_mat[m, p_map['te_hier_23']]
                for target_c in ['te_feature18_5', 'te_feature18_25', 'te_feature18_100', 'te_w24_feature18', 'te_hier_18', 'te_post_lang_10', 'te_f12_18_10']:
                    if target_c in p_map:
                        pr_mat[m, p_map[target_c]] = parent_p
                for zc in ['count_feature18', 'is_seen_post', 'te_post_minus_hier', 'rec_diff_feature18']:
                    if zc in p_map:
                        pr_mat[m, p_map[zc]] = 0.0
                if 'te_hier_logit_18' in p_map:
                    pr_mat[m, p_map['te_hier_logit_18']] = np.log(np.clip(parent_p, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - parent_p, 1e-5, 1.0))

        X_num[:, d1:] = pr_mat
        df = pd.DataFrame(X_num, columns=all_num_names)
        for c in cat_set:
            s_vals = meta_df[c].fillna('__MISSING__').astype(str).to_numpy()
            if post_mask_p > 0.0 and c == 'feature18':
                rng_c = np.random.default_rng(seed + 1)
                s_vals[rng_c.random(n) < post_mask_p] = '__MASKED_POST__'
            df[c] = s_vals
        cat_indices = [list(df.columns).index(c) for c in cat_set]
        pool = Pool(df, label=y_arr, weight=sw_arr, cat_features=cat_indices)
        del df, X_num, pr_mat
        gc.collect()
        return pool

    sw_fit = None
    if a.recency_weight > 0.0:
        t_sec = pd.to_datetime(meta_fit['feature1']).to_numpy().astype('datetime64[s]').astype('int64')
        span = max(1.0, float(t_sec.max() - t_sec.min()))
        frac = (t_sec - t_sec.min()) / span
        sw_fit = ((1.0 - a.recency_weight) + 2.0 * a.recency_weight * frac).astype(np.float32)

    fit_pool = make_pool(mm_fit, fit_idx, cf_fit, pr_fit, meta_fit, y_arr=y_fit, sw_arr=sw_fit, post_mask_p=a.post_mask if not a.full else a.post_mask * 0.5, seed=a.seed)
    del cf_fit, pr_fit, meta_fit; gc.collect()
    ev_pool = make_pool(mm_ev, ev_idx, cf_ev, pr_ev, meta_ev, y_arr=y_ev, sw_arr=None, post_mask_p=0.0, seed=a.seed)
    del cf_ev, pr_ev, meta_ev, tr_meta; gc.collect()

    if a.full:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        iters = max(50, int(conf['best_rounds'] * 1.08))
    else:
        iters = a.iterations

    task_type = 'GPU' if _has_gpu() else 'CPU'
    params = dict(
        iterations=iters,
        depth=a.depth,
        learning_rate=a.lr,
        loss_function='Logloss',
        eval_metric='AUC',
        task_type=task_type,
        thread_count=4,
        random_seed=a.seed,
        l2_leaf_reg=a.l2,
        border_count=a.borders,
        boosting_type='Plain',
        bootstrap_type='Bernoulli',
        subsample=0.8,
        one_hot_max_size=20,
        max_ctr_complexity=a.ctr,
        verbose=200,
        allow_writing_files=False,
    )
    if task_type == 'GPU':
        params['devices'] = '0'

    model = CatBoostClassifier(**params)
    if not a.full:
        model.fit(fit_pool, eval_set=ev_pool, early_stopping_rounds=160, use_best_model=True)
        preds = model.predict_proba(ev_pool)[:, 1].astype(np.float32)
        auc = float(roc_auc_score(y_ev, preds))
        ll = float(log_loss(y_ev, np.clip(preds, 1e-6, 1.0 - 1e-6)))
        best_rounds = int(model.get_best_iteration() or iters) + 1
        np.save(out / f'{a.name}_valid.npy', preds)
        (out / f'{a.name}_validation.json').write_text(json.dumps({
            'auc': auc, 'logloss': ll, 'best_rounds': best_rounds, 'params': params
        }, indent=2))
        print(f"[{a.name}] Val AUC={auc:.5f} logloss={ll:.5f} rounds={best_rounds}", flush=True)
    else:
        model.fit(fit_pool)
        preds = model.predict_proba(ev_pool)[:, 1].astype(np.float32)
        np.save(out / f'{a.name}_test.npy', preds)
        print(f"[{a.name}] Full test mean={preds.mean():.5f} rounds={iters}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--name', default='cat_all_cf_d8')
    p.add_argument('--block', default='all')
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--iterations', type=int, default=2600)
    p.add_argument('--lr', type=float, default=0.032)
    p.add_argument('--l2', type=float, default=18.0)
    p.add_argument('--borders', type=int, default=128)
    p.add_argument('--ctr', type=int, default=1)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--post-mask', type=float, default=0.0)
    p.add_argument('--recency-weight', type=float, default=0.0)
    p.add_argument('--no-post-id', action='store_true')
    p.add_argument('--full', action='store_true')
    a = p.parse_args()
    run(a)
""",

"row_train.py": """\"\"\"Regularized XGBoost (CUDA Hist) and LightGBM training for v13.
Sequential train-then-eval assembly keeps peak RAM < 14GB on 30GB instances.
Only low-cardinality categories (<=60) treated as native categoricals.
\"\"\"
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss


def build_split_df(mm, ridx, sel_idx, sel_names, cf, cf_names, pr, low_cats):
    n = len(ridx)
    d0 = len(sel_names)
    d1 = d0 + len(cf_names)
    all_names = sel_names + cf_names + list(pr.columns)
    X = np.empty((n, len(all_names)), dtype=np.float32)
    for s in range(0, n, 131072):
        e = min(s + 131072, n)
        X[s:e, :d0] = mm[ridx[s:e]][:, sel_idx]
    X[:, d0:d1] = cf
    X[:, d1:] = pr.to_numpy(np.float32)
    df = pd.DataFrame(X, columns=all_names)
    for c in low_cats:
        df[c] = df[c].astype('category')
    del X
    gc.collect()
    return df


def run(a):
    tic = time.time()
    root, out = Path(a.features), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sch = json.loads((root / 'schema.json').read_text())
    names = sch['names']
    sel_names = sch['base'] if a.block == 'base' else names
    sel_idx = [names.index(c) for c in sel_names]
    low_cats = [c for c in sch['categories'] if c in sel_names and len(sch['maps'][c]) <= 60]
    cf_names = json.loads((root / 'cf' / 'cf_schema.json').read_text())['names']

    tr_meta = pd.read_parquet(root / 'train_meta.parquet')
    is_fit = (tr_meta['feature1'] < pd.Timestamp(sch['cutoff'])).to_numpy()
    mm_tr = np.load(root / 'train.npy', mmap_mode='r')

    if not a.full:
        pr_fit = pd.read_parquet(root / 'priors_valid_fit.parquet')
        cf_all = np.load(root / 'cf' / 'cf_valid_split.npy')
        X_fit = build_split_df(mm_tr, np.flatnonzero(is_fit), sel_idx, sel_names, cf_all[is_fit], cf_names, pr_fit, low_cats)
        y_fit = tr_meta.loc[is_fit, 'watched'].to_numpy(np.float32)
        del pr_fit; gc.collect()

        pr_ev = pd.read_parquet(root / 'priors_valid_eval.parquet')
        X_ev = build_split_df(mm_tr, np.flatnonzero(~is_fit), sel_idx, sel_names, cf_all[~is_fit], cf_names, pr_ev, low_cats)
        y_ev = tr_meta.loc[~is_fit, 'watched'].to_numpy(np.float32)
        del pr_ev, cf_all, tr_meta; gc.collect()
    else:
        conf = json.loads((out / f'{a.name}_validation.json').read_text())
        pr_fit = pd.read_parquet(root / 'priors_full_train.parquet')
        cf_fit = np.load(root / 'cf' / 'cf_full_train.npy')
        X_fit = build_split_df(mm_tr, np.arange(len(tr_meta)), sel_idx, sel_names, cf_fit, cf_names, pr_fit, low_cats)
        y_fit = tr_meta['watched'].to_numpy(np.float32)
        del pr_fit, cf_fit, tr_meta; gc.collect()
        X_ev, y_ev = None, None

    if a.full:
        rounds = max(50, int(conf['best_rounds'] * 1.08))
    else:
        rounds = a.rounds

    if a.kind == 'xgb':
        import subprocess
        import xgboost as xgb
        try:
            has_gpu = subprocess.run(['nvidia-smi'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        except Exception:
            has_gpu = False
        device = 'cuda' if has_gpu else 'cpu'
        params = dict(
            objective='binary:logistic', eval_metric='auc', tree_method='hist', device=device,
            learning_rate=a.lr, max_depth=a.depth, subsample=0.8,
            colsample_bytree=0.32, colsample_bylevel=0.5,
            min_child_weight=80, reg_lambda=30.0, reg_alpha=5.0,
            max_bin=256, max_cat_to_onehot=16, seed=a.seed, nthread=4
        )
        dtr = xgb.DMatrix(X_fit, label=y_fit, enable_categorical=True)
        del X_fit; gc.collect()
        if not a.full:
            dev = xgb.DMatrix(X_ev, label=y_ev, enable_categorical=True)
            del X_ev; gc.collect()
            bst = xgb.train(params, dtr, num_boost_round=rounds, evals=[(dev, 'valid')], early_stopping_rounds=120, verbose_eval=100)
            best_r = int(bst.best_iteration) + 1
            pr = bst.predict(dev, iteration_range=(0, best_r)).astype(np.float32)
            auc = float(roc_auc_score(y_ev, pr))
            ll = float(log_loss(y_ev, np.clip(pr, 1e-6, 1.0 - 1e-6)))
            np.save(out / f'{a.name}_valid.npy', pr)
            (out / f'{a.name}_validation.json').write_text(json.dumps({
                'auc': auc, 'logloss': ll, 'best_rounds': best_r, 'seconds': time.time() - tic
            }, indent=2))
            print(f"[{a.name}] XGB Val AUC={auc:.5f} rounds={best_r}", flush=True)
        else:
            bst = xgb.train(params, dtr, num_boost_round=rounds, verbose_eval=200)
            del dtr; gc.collect()
            te_meta = pd.read_parquet(root / 'test_meta.parquet')
            mm_te = np.load(root / 'test.npy', mmap_mode='r')
            pr_ev = pd.read_parquet(root / 'priors_full_test.parquet')
            cf_ev = np.load(root / 'cf' / 'cf_full_test.npy')
            X_ev = build_split_df(mm_te, np.arange(len(te_meta)), sel_idx, sel_names, cf_ev, cf_names, pr_ev, low_cats)
            del pr_ev, cf_ev, te_meta; gc.collect()
            dev = xgb.DMatrix(X_ev, enable_categorical=True)
            del X_ev; gc.collect()
            pr = bst.predict(dev).astype(np.float32)
            np.save(out / f'{a.name}_test.npy', pr)
            print(f"[{a.name}] XGB Full test mean={pr.mean():.5f} rounds={rounds}", flush=True)
    else:
        import lightgbm as lgb
        params = dict(
            objective='binary', metric='auc', boosting_type='gbdt',
            learning_rate=a.lr, num_leaves=a.leaves, max_depth=a.depth,
            feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1,
            min_child_samples=250, reg_lambda=25.0, reg_alpha=5.0,
            n_jobs=4, seed=a.seed, verbose=-1
        )
        dtr = lgb.Dataset(X_fit, label=y_fit, categorical_feature=low_cats, free_raw_data=True).construct()
        del X_fit; gc.collect()
        if not a.full:
            dev = lgb.Dataset(X_ev, label=y_ev, categorical_feature=low_cats, reference=dtr, free_raw_data=False).construct()
            bst = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dev],
                            callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(100)])
            best_r = int(bst.best_iteration or rounds)
            pr = bst.predict(X_ev, num_iteration=best_r).astype(np.float32)
            auc = float(roc_auc_score(y_ev, pr))
            ll = float(log_loss(y_ev, np.clip(pr, 1e-6, 1.0 - 1e-6)))
            np.save(out / f'{a.name}_valid.npy', pr)
            (out / f'{a.name}_validation.json').write_text(json.dumps({
                'auc': auc, 'logloss': ll, 'best_rounds': best_r, 'seconds': time.time() - tic
            }, indent=2))
            print(f"[{a.name}] LGB Val AUC={auc:.5f} rounds={best_r}", flush=True)
        else:
            bst = lgb.train(params, dtr, num_boost_round=rounds)
            del dtr; gc.collect()
            te_meta = pd.read_parquet(root / 'test_meta.parquet')
            mm_te = np.load(root / 'test.npy', mmap_mode='r')
            pr_ev = pd.read_parquet(root / 'priors_full_test.parquet')
            cf_ev = np.load(root / 'cf' / 'cf_full_test.npy')
            X_ev = build_split_df(mm_te, np.arange(len(te_meta)), sel_idx, sel_names, cf_ev, cf_names, pr_ev, low_cats)
            del pr_ev, cf_ev, te_meta; gc.collect()
            pr = bst.predict(X_ev).astype(np.float32)
            np.save(out / f'{a.name}_test.npy', pr)
            print(f"[{a.name}] LGB Full test mean={pr.mean():.5f} rounds={rounds}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--name', required=True)
    p.add_argument('--kind', choices=['xgb', 'lgb'], required=True)
    p.add_argument('--block', default='base')
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--leaves', type=int, default=95)
    p.add_argument('--lr', type=float, default=0.025)
    p.add_argument('--rounds', type=int, default=2500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--full', action='store_true')
    a = p.parse_args()
    run(a)
""",

"blend.py": """\"\"\"Multi-start logit-space Nelder-Mead blending + seen/unseen audit + multi-track CSV output.\"\"\"
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


def to_logit(p):
    return logit(np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6))


def optimize_weights(preds_dict, y_true):
    names = list(preds_dict.keys())
    L = np.column_stack([to_logit(preds_dict[k]) for k in names])
    P = np.column_stack([preds_dict[k].astype(np.float64) for k in names])

    def loss_fn(w):
        w = np.maximum(w, 0.0)
        if w.sum() <= 1e-12:
            return 0.0
        w = w / w.sum()
        return -roc_auc_score(y_true, L @ w)

    rng = np.random.default_rng(42)
    starts = [np.ones(len(names)) / len(names)]
    for i in range(len(names)):
        e = np.full(len(names), 0.04)
        e[i] = 0.7
        starts.append(e / e.sum())
    for _ in range(18):
        starts.append(rng.dirichlet(np.ones(len(names))))

    best_auc, best_w = -1.0, starts[0]
    for s in starts:
        res = minimize(loss_fn, s, method='Nelder-Mead', options={'maxiter': 500})
        w = np.maximum(res.x, 0.0)
        w = w / max(w.sum(), 1e-12)
        a = roc_auc_score(y_true, L @ w)
        if a > best_auc:
            best_auc, best_w = a, w

    weights = {k: float(v) for k, v in zip(names, best_w)}
    logit_pred = expit(L @ best_w)
    prob_pred = P @ best_w
    ranks = [rankdata(P[:, i]) / len(y_true) for i in range(len(names))]
    rank_pred = np.column_stack(ranks) @ best_w
    return weights, logit_pred, prob_pred, rank_pred


def run(a):
    root, out = Path(a.features), Path(a.out)
    models = a.models.split(',')
    tr_meta = pd.read_parquet(root / 'train_meta.parquet')
    sch = json.loads((root / 'schema.json').read_text())
    is_fit = (tr_meta['feature1'] < pd.Timestamp(sch['cutoff'])).to_numpy()
    fit_posts = set(tr_meta.loc[is_fit, 'feature18'].dropna().unique())
    val_meta = tr_meta.loc[~is_fit].reset_index(drop=True)
    y_val = val_meta['watched'].to_numpy(np.int32)
    val_seen = val_meta['feature18'].isin(fit_posts).to_numpy()

    if not a.test:
        preds = {}
        print("=== v13 Individual Validation Results ===", flush=True)
        for m in models:
            p = np.load(out / f'{m}_valid.npy')
            preds[m] = p
            a_all = roc_auc_score(y_val, p)
            a_s = roc_auc_score(y_val[val_seen], p[val_seen]) if val_seen.any() else 0.0
            a_u = roc_auc_score(y_val[~val_seen], p[~val_seen]) if (~val_seen).any() else 0.0
            print(f"  {m:18s} | all={a_all:.6f} seen={a_s:.6f} unseen={a_u:.6f}", flush=True)

        weights, l_pred, p_pred, r_pred = optimize_weights(preds, y_val)
        l_auc = roc_auc_score(y_val, l_pred)
        p_auc = roc_auc_score(y_val, p_pred)
        r_auc = roc_auc_score(y_val, r_pred)

        l_raw = to_logit(l_pred)
        best_delta, best_cal_auc = 0.0, l_auc
        for d in np.linspace(-0.20, 0.35, 23):
            adj = l_raw.copy()
            adj[~val_seen] += d
            ca = roc_auc_score(y_val, expit(adj))
            if ca > best_cal_auc + 1e-6:
                best_cal_auc, best_delta = ca, float(d)

        report = {
            'weights': weights,
            'logit_auc': float(l_auc),
            'prob_auc': float(p_auc),
            'rank_auc': float(r_auc),
            'best_unseen_delta': best_delta,
            'calibrated_auc': float(best_cal_auc),
            'val_seen_frac': float(val_seen.mean()),
        }
        (out / 'v13_weights.json').write_text(json.dumps(report, indent=2))
        np.save(out / 'champion_v13_logit_valid.npy', l_pred)
        print(f"\\n[v13 Blend] logit_auc={l_auc:.6f} prob_auc={p_auc:.6f} rank_auc={r_auc:.6f} cal_delta={best_delta:+.3f}->{best_cal_auc:.6f}", flush=True)
        print("Weights:", json.dumps(weights, indent=2), flush=True)
    else:
        rep = json.loads((out / 'v13_weights.json').read_text())
        weights = rep['weights']
        sub = pd.read_parquet(Path(a.data) / 'test.parquet', columns=['id']).copy()
        names = [m for m, w in weights.items() if w > 0.0]
        w_vec = np.array([weights[m] for m in names], dtype=np.float64)
        w_vec /= w_vec.sum()

        test_mats = [np.load(out / f'{m}_test.npy').astype(np.float64) for m in names]
        L_te = np.column_stack([to_logit(p) for p in test_mats])
        P_te = np.column_stack(test_mats)
        R_te = np.column_stack([rankdata(p) / len(sub) for p in test_mats])

        l_test = expit(L_te @ w_vec)
        p_test = P_te @ w_vec
        r_test = R_te @ w_vec

        np.save(out / 'champion_v13_logit_test.npy', l_test.astype(np.float32))
        for fname, arr in [
            ('submission_v13_logit_champion.csv', l_test),
            ('submission_v13_prob_blend.csv', p_test),
            ('submission_v13_rank_apex.csv', r_test),
            ('submission.csv', l_test),
        ]:
            out_df = sub.copy()
            out_df['watched'] = arr
            out_df.to_csv(fname, index=False)
            print(f"Wrote {fname}: rows={len(out_df):,}, mean={arr.mean():.5f}, range=[{arr.min():.5f}, {arr.max():.5f}]", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', default='features')
    p.add_argument('--out', default='artifacts')
    p.add_argument('--data', default='/kaggle/input/competitions/sharechat')
    p.add_argument('--models', required=True)
    p.add_argument('--test', action='store_true')
    a = p.parse_args()
    run(a)
""",
}


def find_data_dir():
    for d in ['/kaggle/input/competitions/sharechat', '/kaggle/input/sharechat', './sharechat_data', '.']:
        p = Path(d)
        if (p / 'train.parquet').exists() and (p / 'test.parquet').exists():
            return str(p)
    return '/kaggle/input/competitions/sharechat'


def run_step(cmd, desc):
    tic = time.time()
    print(f"\\n>>> [{time.strftime('%X')}] {desc}", flush=True)
    print(f"    CMD: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError(f"Step failed (rc={rc}): {desc}")
    print(f"<<< [{time.strftime('%X')}] DONE in {time.time() - tic:.1f}s: {desc}", flush=True)


def main():
    work = Path('.')
    for fname, content in SOURCES.items():
        (work / fname).write_text(content)
    data_dir = os.environ.get('SHARECHAT_DATA_DIR', find_data_dir())
    py = sys.executable

    run_step([py, 'smoke_test.py'], 'Synthetic batch-invariance & unit tests')
    run_step([py, 'row_features.py', '--data', data_dir, '--out', 'features'], 'Extract row features & fixed aligned geometry')
    run_step([py, 'cf_centroids.py', '--features', 'features', '--out', 'features/cf'], 'Build Contrastive CF Centroids (valid & full)')
    run_step([py, 'train_priors.py', '--features', 'features'], 'Build Hierarchical + Recency TE & Cohort Z-Scores')

    models_cfg = [
        ('tt_deepfm_dcn', 'tt_deepfm_dcn.py', ['--epochs', '14', '--batch', '4096', '--lr', '0.001', '--width', '512', '--seed', '42']),
        ('cat_all_cf_d8', 'cat_train.py', ['--block', 'all', '--depth', '8', '--iterations', '2600', '--lr', '0.032', '--l2', '18', '--seed', '17', '--post-mask', '0.10']),
        ('cat_recency_d8', 'cat_train.py', ['--block', 'all', '--depth', '8', '--iterations', '2600', '--lr', '0.032', '--l2', '18', '--seed', '42', '--recency-weight', '0.30']),
        ('cat_hier_d9', 'cat_train.py', ['--block', 'base', '--depth', '9', '--iterations', '2200', '--lr', '0.03', '--l2', '24', '--seed', '123']),
        ('cat_coldstart_cf', 'cat_train.py', ['--block', 'all', '--depth', '8', '--iterations', '2400', '--lr', '0.032', '--l2', '20', '--seed', '77', '--no-post-id']),
        ('xgb_reg_cf', 'row_train.py', ['--kind', 'xgb', '--block', 'all', '--depth', '8', '--lr', '0.025', '--rounds', '2500', '--seed', '42']),
        ('lgb_reg_cf', 'row_train.py', ['--kind', 'lgb', '--block', 'base', '--depth', '8', '--leaves', '95', '--lr', '0.025', '--rounds', '2500', '--seed', '42']),
    ]

    for m_name, script, args in models_cfg:
        run_step([py, script, '--features', 'features', '--out', 'artifacts', '--name', m_name] + args, f"Valid fit: {m_name}")
        run_step([py, script, '--features', 'features', '--out', 'artifacts', '--name', m_name] + args + ['--full'], f"Full refit: {m_name}")
        gc.collect()

    model_list = ','.join(m[0] for m in models_cfg)
    run_step([py, 'blend.py', '--features', 'features', '--out', 'artifacts', '--data', data_dir, '--models', model_list], 'Optimize v13 logit blend')
    run_step([py, 'blend.py', '--features', 'features', '--out', 'artifacts', '--data', data_dir, '--models', model_list, '--test'], 'Generate v13 test submissions')
    print(f"\\n>>> [{time.strftime('%X')}] ALL V13 GRANDMASTER OPERATIONS COMPLETE!", flush=True)


if __name__ == '__main__':
    main()
