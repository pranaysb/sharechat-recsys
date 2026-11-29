"""
Context-Aware Stage-2 Meta-Stacker (Logistic + Shallow Regularized LightGBM)
===============================================================================
Routes trust weights dynamically using strictly frozen train-only post/author/topic
counts & circadian time (100% row-independent at test inference).
Evaluated via 5-fold GroupKFold(groups=request_id) OOF on the temporal holdout.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def to_logit(p):
    return logit(np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6))


def compute_context_features(meta_fit, meta_eval, pred_logits):
    cnt18 = meta_fit['feature18'].fillna('__M__').value_counts()
    cnt23 = meta_fit['feature23'].fillna('__M__').value_counts()
    cnt20 = meta_fit['feature20'].fillna('__M__').value_counts()

    c18 = meta_eval['feature18'].fillna('__M__').map(cnt18).fillna(0).to_numpy(np.float64)
    c23 = meta_eval['feature23'].fillna('__M__').map(cnt23).fillna(0).to_numpy(np.float64)
    c20 = meta_eval['feature20'].fillna('__M__').map(cnt20).fillna(0).to_numpy(np.float64)

    is_seen_post = (c18 > 0).astype(np.float64)
    is_seen_auth = (c23 > 0).astype(np.float64)
    hour = pd.to_datetime(meta_eval['feature1']).dt.hour.to_numpy(np.float64)

    l_mean = pred_logits.mean(axis=1)
    l_std = pred_logits.std(axis=1)
    l_span = pred_logits.max(axis=1) - pred_logits.min(axis=1)

    # Context columns alongside individual model logits
    ctx = np.column_stack([
        pred_logits,
        l_mean,
        l_std,
        l_span,
        is_seen_post,
        is_seen_auth,
        np.log1p(c18),
        np.log1p(c23),
        np.log1p(c20),
        l_mean * is_seen_post,
        l_mean * (1.0 - is_seen_post),
        np.sin(hour * 2.0 * np.pi / 24.0),
        np.cos(hour * 2.0 * np.pi / 24.0),
    ])
    return ctx, is_seen_post > 0.5


def collect_models(dirs, include_v7=True):
    items = []
    v7_val = Path('artifacts/artifacts/champion_v7_row_champion_valid.npy')
    v7_te = Path('/tmp/past_subs/58675564.raw')
    if include_v7 and v7_val.exists() and v7_te.exists():
        items.append(('v7', np.load(v7_val), pd.read_csv(v7_te)['watched'].to_numpy()))

    for tag, d_str in dirs:
        if not d_str:
            continue
        d = Path(d_str)
        for vp in sorted(d.glob('*_valid.npy')):
            base = vp.name[:-len('_valid.npy')]
            if base.startswith('champion_'):
                continue
            tp = d / f'{base}_test.npy'
            if tp.exists():
                items.append((f'{tag}_{base}', np.load(vp), np.load(tp)))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--meta-root', default='features/features')
    p.add_argument('--sample', default='sample_submission.csv')
    p.add_argument('--v12-dir', default='')
    p.add_argument('--v13-dir', default='')
    p.add_argument('--v14-dir', default='')
    p.add_argument('--out-prefix', default='submissions/submission_stage2')
    p.add_argument('--include-v11', action='store_true')
    a = p.parse_args()

    root = Path(a.meta_root)
    tr = pd.read_parquet(root / 'train_meta.parquet')
    te = pd.read_parquet(root / 'test_meta.parquet')
    cutoff = pd.Timestamp('2026-10-27 18:00:00')
    fit_m = (tr['feature1'] < cutoff).to_numpy()
    fit_df = tr.loc[fit_m].reset_index(drop=True)
    val_df = tr.loc[~fit_m].reset_index(drop=True)
    y_val = val_df['watched'].to_numpy(np.int32)
    req_val = val_df['request_id'].to_numpy()

    dirs = [('v12', a.v12_dir), ('v13', a.v13_dir), ('v14', a.v14_dir)]
    if a.include_v11:
        dirs.append(('v11', '/tmp/v11_out/artifacts'))
    items = collect_models(dirs)
    assert items, "No valid+test model pairs found."

    # Exclude any model with inverted unseen test ratio (<1.0)
    tr_posts = set(tr['feature18'].dropna().unique())
    te_seen_mask = te['feature18'].isin(tr_posts).to_numpy()
    filtered = []
    for name, vp, tp in items:
        r = tp[~te_seen_mask].mean() / max(tp[te_seen_mask].mean(), 1e-8)
        if r >= 1.0:
            filtered.append((name, vp, tp))
        else:
            print(f"Skipping shifted model {name} (test u/s ratio={r:.3f})")

    names = [x[0] for x in filtered]
    Lv = np.column_stack([to_logit(x[1]) for x in filtered])
    Lt = np.column_stack([to_logit(x[2]) for x in filtered])

    # Validation meta uses counts fitted strictly on fit_df; test uses all tr
    Xv, v_seen = compute_context_features(fit_df, val_df, Lv)
    Xt, t_seen = compute_context_features(tr, te, Lt)

    gkf = list(GroupKFold(5).split(Xv, y_val, req_val))
    oof_lr = np.zeros(len(y_val), dtype=np.float64)
    oof_lgb = np.zeros(len(y_val), dtype=np.float64)
    test_lr = np.zeros(len(te), dtype=np.float64)
    test_lgb = np.zeros(len(te), dtype=np.float64)

    lgb_params = dict(
        objective='binary', metric='auc', learning_rate=0.02,
        num_leaves=7, max_depth=3, min_child_samples=2000,
        feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
        reg_lambda=100.0, reg_alpha=10.0, n_jobs=4, verbose=-1, seed=42
    )

    for f, (it, iv) in enumerate(gkf):
        sc = StandardScaler()
        Xs_tr = sc.fit_transform(Xv[it])
        Xs_va = sc.transform(Xv[iv])
        Xs_te = sc.transform(Xt)
        lr = LogisticRegression(C=0.05, max_iter=300)
        lr.fit(Xs_tr, y_val[it])
        oof_lr[iv] = lr.predict_proba(Xs_va)[:, 1]
        test_lr += lr.predict_proba(Xs_te)[:, 1] / 5.0

        dtr = lgb.Dataset(Xv[it], label=y_val[it])
        dva = lgb.Dataset(Xv[iv], label=y_val[iv], reference=dtr)
        bst = lgb.train(
            lgb_params, dtr, num_boost_round=600, valid_sets=[dva],
            callbacks=[lgb.early_stopping(40, verbose=False)]
        )
        oof_lgb[iv] = bst.predict(Xv[iv], num_iteration=bst.best_iteration)
        test_lgb += bst.predict(Xt, num_iteration=bst.best_iteration) / 5.0

    auc_lr = roc_auc_score(y_val, oof_lr)
    auc_lgb = roc_auc_score(y_val, oof_lgb)
    comb_oof = 0.5 * to_logit(oof_lr) + 0.5 * to_logit(oof_lgb)
    auc_comb = roc_auc_score(y_val, comb_oof)
    print(f"5-Fold GroupKFold OOF on val ({len(names)} models={names}):")
    print(f"  Stage2 LogitReg : all={auc_lr:.6f} seen={roc_auc_score(y_val[v_seen], oof_lr[v_seen]):.6f} uns={roc_auc_score(y_val[~v_seen], oof_lr[~v_seen]):.6f}")
    print(f"  Stage2 ShallowLGB: all={auc_lgb:.6f} seen={roc_auc_score(y_val[v_seen], oof_lgb[v_seen]):.6f} uns={roc_auc_score(y_val[~v_seen], oof_lgb[~v_seen]):.6f}")
    print(f"  Stage2 50/50 Logit: all={auc_comb:.6f}")

    sub = pd.read_csv(a.sample)
    test_comb = expit(0.5 * to_logit(test_lr) + 0.5 * to_logit(test_lgb))
    for tag, arr in [('lr', test_lr), ('lgb', test_lgb), ('comb', test_comb)]:
        out_p = Path(f'{a.out_prefix}_{tag}.csv')
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_df = sub.copy()
        out_df['watched'] = arr
        out_df.to_csv(out_p, index=False)
        print(f"Saved {out_p} | mean={arr.mean():.5f} u/s={arr[~t_seen].mean()/arr[t_seen].mean():.3f}")


if __name__ == '__main__':
    main()
