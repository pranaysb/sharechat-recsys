import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

print("Testing multi-model pipeline components...")

# 1. Synthetic dataset
n_train = 500
n_val = 200
n_features = 30
rng = np.random.default_rng(42)

X_tr = rng.normal(size=(n_train, n_features)).astype(np.float32)
y_tr = rng.binomial(1, 0.05, size=n_train).astype(np.float32)
X_v = rng.normal(size=(n_val, n_features)).astype(np.float32)
y_v = rng.binomial(1, 0.05, size=n_val).astype(np.float32)

# Ensure at least one positive in val
y_v[0] = 1

# 2. LightGBM
ds_tr = lgb.Dataset(X_tr, label=y_tr)
ds_v = lgb.Dataset(X_v, label=y_v, reference=ds_tr)
lgb_params = {
    'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.1,
    'num_leaves': 15, 'verbosity': -1, 'seed': 42
}
lgb_bst = lgb.train(lgb_params, ds_tr, num_boost_round=30, valid_sets=[ds_v])
lgb_preds = lgb_bst.predict(X_v)
print(f"✓ LightGBM test passed. Val AUC: {roc_auc_score(y_v, lgb_preds):.4f}")

# 3. XGBoost
dtr = xgb.DMatrix(X_tr, label=y_tr)
dv = xgb.DMatrix(X_v, label=y_v)
xgb_params = {
    'objective': 'binary:logistic', 'eval_metric': 'auc', 'learning_rate': 0.1,
    'max_depth': 4, 'seed': 42, 'tree_method': 'hist'
}
xgb_bst = xgb.train(xgb_params, dtr, num_boost_round=30, evals=[(dv, 'val')], verbose_eval=False)
xgb_preds = xgb_bst.predict(dv)
print(f"✓ XGBoost test passed. Val AUC: {roc_auc_score(y_v, xgb_preds):.4f}")

# 4. Nelder-Mead Pointwise Blending
preds = [lgb_preds, xgb_preds]
def obj(w):
    w = np.maximum(w, 0)
    w = w / (np.sum(w) + 1e-8)
    b = w[0] * preds[0] + w[1] * preds[1]
    return -roc_auc_score(y_v, b)

res = minimize(obj, [0.5, 0.5], method='Nelder-Mead')
opt_w = np.maximum(res.x, 0)
opt_w = opt_w / np.sum(opt_w)
blend = opt_w[0] * preds[0] + opt_w[1] * preds[1]
print(f"✓ Blending test passed. Blend AUC: {roc_auc_score(y_v, blend):.4f}, Weights: {opt_w}")

print("All components verified successfully!")
