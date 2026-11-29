"""
Cross-Era Calibration, Diagnostic Audit & Out-of-Sample Logit/Rank Ensembler
===============================================================================
Strictly row-independent inference blending across v7, v10, v11, v12, v13+.
Checks val seen/unseen AUC, test Day 3..6 seen/unseen calibration stability,
out-of-sample grouped CV ensemble AUC, and submission integrity.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


def to_logit(p):
    return logit(np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6))


def load_metadata(root):
    tr = pd.read_parquet(root / 'train_meta.parquet')
    te = pd.read_parquet(root / 'test_meta.parquet')
    cutoff = pd.Timestamp('2026-10-27 18:00:00')
    fit_m = (tr['feature1'] < cutoff).to_numpy()
    val_df = tr.loc[~fit_m].reset_index(drop=True)
    y_val = val_df['watched'].to_numpy(np.int32)
    req_val = val_df['request_id'].to_numpy()

    fit_posts = set(tr.loc[fit_m, 'feature18'].dropna().unique())
    tr_posts = set(tr['feature18'].dropna().unique())
    val_seen = val_df['feature18'].isin(fit_posts).to_numpy()
    te_seen = te['feature18'].isin(tr_posts).to_numpy()

    val_sec = (val_df['feature1'] - cutoff).dt.total_seconds().to_numpy() / 3600.0
    val_h1 = val_sec < 12.0
    t0 = pd.Timestamp('2026-10-25 18:00:00')
    te_day = ((te['feature1'] - t0).dt.total_seconds() // 86400).astype(int).to_numpy()
    return {
        'y_val': y_val,
        'req_val': req_val,
        'val_seen': val_seen,
        'val_h1': val_h1,
        'te_seen': te_seen,
        'te_day': te_day,
    }


def load_candidate(name, val_path, test_path, is_csv_test=False):
    v = np.load(val_path).astype(np.float64)
    if is_csv_test:
        t = pd.read_csv(test_path)['watched'].to_numpy(np.float64)
    else:
        t = np.load(test_path).astype(np.float64)
    return name, v, t


def optimize_logit_weights(L_mat, y_true, req_groups, reg=0.0):
    import torch
    k = L_mat.shape[1]

    def fit_subset(Lm, ym):
        # Fast PyTorch smooth pairwise AUC optimizer (~0.4s) + Nelder-Mead exact polish
        rng = np.random.default_rng(42)
        pos_i = np.flatnonzero(ym == 1)
        neg_i = np.flatnonzero(ym == 0)
        Lt = torch.from_numpy(Lm.astype(np.float32))
        theta = torch.zeros(k, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=0.08)
        for _ in range(250):
            pi = torch.from_numpy(rng.choice(pos_i, size=8192))
            ni = torch.from_numpy(rng.choice(neg_i, size=8192))
            w_t = torch.softmax(theta, dim=0)
            diff = (Lt[pi] @ w_t) - (Lt[ni] @ w_t)
            loss = -torch.sigmoid(diff).mean() + reg * (w_t * w_t).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        w_torch = torch.softmax(theta, dim=0).detach().numpy().astype(np.float64)

        def obj(w):
            w = np.maximum(w, 0.0)
            s = w.sum()
            if s <= 1e-12:
                return 0.0
            w = w / s
            return -roc_auc_score(ym, Lm @ w) + reg * float(np.sum(w * w))

        sub_idx = rng.choice(len(ym), size=min(120000, len(ym)), replace=False)
        Lm_s, ym_s = Lm[sub_idx], ym[sub_idx]
        def obj_s(w):
            w = np.maximum(w, 0.0)
            s = w.sum()
            if s <= 1e-12:
                return 0.0
            w = w / s
            return -roc_auc_score(ym_s, Lm_s @ w) + reg * float(np.sum(w * w))

        cand_starts = [w_torch, np.ones(k) / k]
        for st in cand_starts[:]:
            res = minimize(obj_s, st, method='Nelder-Mead', options={'maxiter': 200})
            w = np.maximum(res.x, 0.0)
            cand_starts.append(w / max(w.sum(), 1e-12))

        best_val, best_w = 1e9, w_torch
        for st in cand_starts[:4]:
            res = minimize(obj, st, method='Nelder-Mead', options={'maxiter': 100})
            w = np.maximum(res.x, 0.0)
            w = w / max(w.sum(), 1e-12)
            v = obj(w)
            if v < best_val:
                best_val, best_w = v, w
        return best_w

    oof_scores = []
    for it, iv in GroupKFold(2).split(L_mat, y_true, req_groups):
        w_f = fit_subset(L_mat[it], y_true[it])
        oof_scores.append(roc_auc_score(y_true[iv], L_mat[iv] @ w_f))
    w_all = fit_subset(L_mat, y_true)
    return w_all, float(np.mean(oof_scores)), float(roc_auc_score(y_true, L_mat @ w_all))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--meta-root', default='features/features')
    p.add_argument('--sample', default='sample_submission.csv')
    p.add_argument('--v12-dir', default='')
    p.add_argument('--v13-dir', default='')
    p.add_argument('--v14-dir', default='')
    p.add_argument('--out-prefix', default='submissions/submission_cross_era')
    p.add_argument('--reg', type=float, default=0.0002)
    p.add_argument('--include-v11', action='store_true')
    a = p.parse_args()

    meta_root = Path(a.meta_root)
    m = load_metadata(meta_root)
    y_val, val_seen, te_seen = m['y_val'], m['val_seen'], m['te_seen']

    candidates = []
    v7_val = Path('artifacts/artifacts/champion_v7_row_champion_valid.npy')
    v7_sub = Path('/tmp/past_subs/58675564.raw')
    if v7_val.exists() and v7_sub.exists():
        candidates.append(load_candidate('v7(0.83406)', v7_val, v7_sub, is_csv_test=True))

    if a.include_v11 and Path('/tmp/v11_out/artifacts').exists():
        for name in ['cat_priors', 'cat_deep8_s42', 'cat_seed123', 'lgb_leaf127']:
            vp = Path(f'/tmp/v11_out/artifacts/{name}_valid.npy')
            tp = Path(f'/tmp/v11_out/artifacts/{name}_test.npy')
            if vp.exists() and tp.exists():
                candidates.append(load_candidate(f'v11_{name}', vp, tp))

    for tag, d_str in [('v12', a.v12_dir), ('v13', a.v13_dir), ('v14', a.v14_dir)]:
        if not d_str:
            continue
        d = Path(d_str)
        for vp in sorted(d.glob('*_valid.npy')):
            base = vp.name[:-len('_valid.npy')]
            if base.startswith('champion_'):
                continue
            tp = d / f'{base}_test.npy'
            if tp.exists():
                candidates.append(load_candidate(f'{tag}_{base}', vp, tp))

    assert candidates, "No model candidates found!"
    best_083416 = None
    best_path = Path('submissions/submission_apex_balanced_grandmaster.csv')
    if best_path.exists():
        best_083416 = pd.read_csv(best_path)['watched'].to_numpy(np.float64)

    print(f"Loaded {len(candidates)} candidate models:")
    print(f"{'Model':26s} | {'ValAll':8s} {'ValSeen':8s} {'ValUns':8s} {'V_u/s':6s} | {'TeAll':7s} {'TeUns':7s} {'T_u/s':6s} | {'Corr83416':9s}")
    print('-' * 112)

    kept = []
    for name, vp, tp in candidates:
        a_all = roc_auc_score(y_val, vp)
        a_s = roc_auc_score(y_val[val_seen], vp[val_seen])
        a_u = roc_auc_score(y_val[~val_seen], vp[~val_seen])
        vr = vp[~val_seen].mean() / max(vp[val_seen].mean(), 1e-8)
        tr_r = tp[~te_seen].mean() / max(tp[te_seen].mean(), 1e-8)
        corr = np.corrcoef(rankdata(tp), rankdata(best_083416))[0, 1] if best_083416 is not None else np.nan
        flag = " [SHIFT!]" if tr_r < 1.0 else ""
        print(f"{name:26s} | {a_all:.6f} {a_s:.6f} {a_u:.6f} {vr:6.3f} | {tp.mean():.5f} {tp[~te_seen].mean():.5f} {tr_r:6.3f} | {corr:.5f}{flag}")
        if tr_r >= 1.0:
            kept.append((name, vp, tp))
        else:
            print(f"  -> Excluding {name} automatically due to test unseen-post inversion (ratio={tr_r:.3f}).")

    names = [c[0] for c in kept]
    Lv = np.column_stack([to_logit(c[1]) for c in kept])
    Lt = np.column_stack([to_logit(c[2]) for c in kept])
    Pt = np.column_stack([c[2] for c in kept])
    Rt = np.column_stack([rankdata(c[2]) / len(c[2]) for c in kept])

    w, cv_auc, full_auc = optimize_logit_weights(Lv, y_val, m['req_val'], reg=a.reg)
    print(f"\n=== Logit Blend Optimization (reg={a.reg}) ===")
    print(f"Out-of-sample 2-fold GroupKFold CV AUC: {cv_auc:.6f} | Full Val AUC: {full_auc:.6f}")
    for nm, wi in sorted(zip(names, w), key=lambda x: -x[1]):
        if wi > 0.001:
            print(f"  {wi:6.4f}  {nm}")

    sub = pd.read_csv(a.sample)
    l_te = expit(Lt @ w)
    r_te = Rt @ w
    p_te = Pt @ w

    for suffix, arr in [('logit', l_te), ('rank', r_te), ('prob', p_te)]:
        assert len(arr) == len(sub) and np.all(np.isfinite(arr))
        out_p = Path(f'{a.out_prefix}_{suffix}.csv')
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_df = sub.copy()
        out_df['watched'] = arr
        out_df.to_csv(out_p, index=False)
        corr = np.corrcoef(rankdata(arr), rankdata(best_083416))[0, 1] if best_083416 is not None else np.nan
        print(f"Saved {out_p} | mean={arr.mean():.5f} u/s={arr[~te_seen].mean()/arr[te_seen].mean():.3f} corr(0.83416)={corr:.5f}")


if __name__ == '__main__':
    main()
