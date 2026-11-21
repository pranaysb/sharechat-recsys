import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from sklearn.metrics import roc_auc_score

print("Local test script initializing...")

# Test synthetic generation
n_samples = 200
rng = np.random.default_rng(42)

# Numeric
num_cols = [f'feature{i}' for i in [3, 37, 38, 53, 54, 55, 56]]
data = {c: rng.normal(size=n_samples).astype(np.float32) for c in num_cols}

# Categorical
cats = [f'feature{i}' for i in range(6, 26) if i not in [15, 18, 23, 24]]
for c in cats:
    data[c] = [f"cat_{rng.integers(0, 5)}" for _ in range(n_samples)]

# High cardinality
data['feature5'] = [f"user_{rng.integers(0, 20)}" for _ in range(n_samples)]
data['feature18'] = [f"post_{rng.integers(0, 30)}" for _ in range(n_samples)]
data['feature23'] = [f"author_{rng.integers(0, 10)}" for _ in range(n_samples)]
data['feature24'] = [f"ent_{rng.integers(0, 10)}" for _ in range(n_samples)]

# 14 embeddings
embs = [f'feature{i}' for i in list(range(26, 33)) + list(range(40, 47))]
for c in embs:
    arr = rng.normal(size=(n_samples, 32)).astype(np.float32)
    data[c] = pa.array(arr.tolist(), type=pa.list_(pa.float32()))

data['feature1'] = pd.date_range("2026-10-25", periods=n_samples, freq="15min")
data['watched'] = rng.binomial(1, 0.05, size=n_samples)

print("Generated synthetic table successfully.")

# Import pipeline functions
from sharechat_recsys.src.pipeline import row_transform, fit_target_priors, CAT_LOW, EMB_ALL

tbl = pa.Table.from_pydict(data)
cat_maps = {c: {v: i for i, v in enumerate(sorted(set(data[c])))} for c in CAT_LOW}
X, names, base_names = row_transform(tbl, num_cols, cat_maps)
print(f"Transformed X shape: {X.shape}, base names count: {len(base_names)}, total features: {len(names)}")

# Verify row invariance
one_X, _, _ = row_transform(tbl.slice(10, 1), num_cols, cat_maps)
np.testing.assert_allclose(one_X[0], X[10], rtol=1e-5, atol=1e-5)
print("PASS: Verified row invariance on synthetic data.")
