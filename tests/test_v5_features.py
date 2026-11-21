import numpy as np
import pandas as pd
import pyarrow as pa

print("Testing v5 features...")

n_samples = 100
rng = np.random.default_rng(42)

num_cols = [f'feature{i}' for i in [3, 37, 38, 39, 53, 54, 55, 56]]
data = {c: rng.normal(size=n_samples).astype(np.float32) for c in num_cols}

cats = [f'feature{i}' for i in range(6, 26) if i not in [15, 18, 23, 24]]
for c in cats:
    data[c] = [f"cat_{rng.integers(0, 5)}" for _ in range(n_samples)]

data['feature5'] = [f"u_{i}" for i in range(n_samples)]
data['feature18'] = [f"p_{i}" for i in range(n_samples)]
data['feature23'] = [f"a_{i}" for i in range(n_samples)]
data['feature24'] = [f"e_{i}" for i in range(n_samples)]

embs = [f'feature{i}' for i in list(range(26, 33)) + list(range(40, 47))]
for c in embs:
    arr = rng.normal(size=(n_samples, 32)).astype(np.float32)
    data[c] = pa.array(arr.tolist(), type=pa.list_(pa.float32()))

data['feature1'] = pd.date_range("2026-10-25", periods=n_samples, freq="15min")
data['watched'] = rng.binomial(1, 0.05, size=n_samples)

tbl = pa.Table.from_pydict(data)
cat_maps = {c: {v: i for i, v in enumerate(sorted(set(data[c])))} for c in cats}

# Test transform
EMB_USER = [f'feature{i}' for i in range(26, 33)]
EMB_POST = [f'feature{i}' for i in range(40, 47)]
EMB_ALL = EMB_USER + EMB_POST
NUM_PAIRS = [(53, 54), (37, 38), (55, 56), (37, 39), (53, 56)]

def matrix_from_col(col):
    n_rows = len(col)
    out = np.full((n_rows, 32), np.nan, dtype=np.float32)
    offset = 0
    for ch in col.chunks:
        valid = ~ch.is_null().to_numpy(zero_copy_only=False)
        flat = ch.flatten().to_numpy(zero_copy_only=False)
        out[np.flatnonzero(valid) + offset] = flat.reshape(-1, 32)
        offset += len(ch)
    return out

def row_transform(t, numeric_cols, cat_maps):
    vals = {}
    for c in numeric_cols:
        vals[c] = t[c].to_numpy(zero_copy_only=False).astype(np.float32)
    for c in cats:
        vals[c] = t[c].to_pandas().map(cat_maps[c]).to_numpy(np.float32)
        
    M = {c: matrix_from_col(t[c]) for c in EMB_ALL}
    norms = {c: np.linalg.norm(M[c], axis=1) for c in EMB_ALL}
    for c in EMB_ALL:
        vals[f'norm_{c}'] = norms[c]
        
    cos_list = []
    for u in EMB_USER:
        for p in EMB_POST:
            dot = np.sum(M[u] * M[p], axis=1)
            vals[f'dot_{u}_{p}'] = dot
            cos = dot / (norms[u] * norms[p] + 1e-6)
            vals[f'cos_{u}_{p}'] = cos
            vals[f'l2_{u}_{p}'] = np.linalg.norm(M[u] - M[p], axis=1)
            cos_list.append(cos)
            
    vals['mean_cos_u'] = np.mean(cos_list, axis=0)
    vals['max_cos_u'] = np.max(cos_list, axis=0)
    vals['std_cos_u'] = np.std(cos_list, axis=0)
            
    for i in range(7):
        u, p = EMB_USER[i], EMB_POST[i]
        vals[f'norm_ratio_{u}_{p}'] = norms[u] / (norms[p] + 1e-6)
        vals[f'l1_{u}_{p}'] = np.sum(np.abs(M[u] - M[p]), axis=1)
            
    for u, p in [('feature30', 'feature46'), ('feature32', 'feature43'), ('feature31', 'feature44')]:
        for d in range(32):
            vals[f'prod_{u}_{p}_{d}'] = M[u][:, d] * M[p][:, d]
            
    timestamps = t['feature1'].to_pandas().dt
    vals['minute'] = timestamps.minute.to_numpy(np.float32)
    vals['hour_sin'] = np.sin(vals['feature3'] * 2.0 * np.pi / 24.0).astype(np.float32)
    vals['hour_cos'] = np.cos(vals['feature3'] * 2.0 * np.pi / 24.0).astype(np.float32)
    
    dayofweek = timestamps.dayofweek.to_numpy(np.float32)
    vals['day_sin'] = np.sin(dayofweek * 2.0 * np.pi / 7.0).astype(np.float32)
    vals['day_cos'] = np.cos(dayofweek * 2.0 * np.pi / 7.0).astype(np.float32)
    vals['is_weekend'] = (dayofweek >= 5).astype(np.float32)
    vals['is_night'] = ((vals['feature3'] >= 23) | (vals['feature3'] <= 5)).astype(np.float32)
    
    vals['num_missing'] = np.isnan(np.stack([vals[c] for c in numeric_cols], axis=1)).sum(1).astype(np.float32)
    vals['emb_missing'] = np.isnan(np.stack(list(norms.values()), axis=1)).sum(1).astype(np.float32)
    
    for a, b in NUM_PAIRS:
        xa, xb = vals[f'feature{a}'], vals[f'feature{b}']
        vals[f'ratio_{a}_{b}'] = (xa / (np.abs(xb) + 1.0)).astype(np.float32)
        vals[f'diff_{a}_{b}'] = (xa - xb).astype(np.float32)
    vals['prod_53_54'] = (vals['feature53'] * vals['feature54'] / 1000.0).astype(np.float32)
        
    X = np.column_stack(list(vals.values())).astype(np.float32)
    return X, list(vals.keys())

X, names = row_transform(tbl, num_cols, cat_maps)
print(f"Features: {len(names)}, shape: {X.shape}")

# Test slice invariance
test_slice, _ = row_transform(tbl.slice(10, 1), num_cols, cat_maps)
np.testing.assert_allclose(test_slice[0], X[10], rtol=1e-5, atol=1e-5)
print("✓ Invariance passed perfectly!")
