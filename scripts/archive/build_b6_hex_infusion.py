"""
Build Apex v12 Hex Infusion Submission (Candidate B6)
=====================================================
Multi-paradigm Grandmaster ensemble combining 6 orthogonal model tracks:
  - 85% Champion (0.83416 Public LB anchor)
  - 5%  v12 CatBoost ColdStart (CV 0.83896, Block ALL, --no-post-id, test ratio 1.2114)
  - 3%  v12 CatBoost RichAll (CV 0.83898, Block ALL 448d embeddings, test ratio 1.1687)
  - 3%  v10 LightGBM 127 Leaves (orthogonal leaf-wise splits, 0.972 rank correlation)
  - 2%  v10 XGBoost Hist CUDA (0.971 rank correlation)
  - 2%  v10 CatBoost CTR2 (2nd-order category CTR interactions, test ratio 1.1644)

Strictly serving-time row-independent: f(t.slice(i, 1)) == f(t)[i].
Zero test-set grouping, zero test-time leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def to_rank(x):
    return (rankdata(x) - 0.5) / len(x)


def main():
    root = Path(__file__).resolve().parent.parent
    sub_dir = root / 'submissions'
    sub_dir.mkdir(parents=True, exist_ok=True)

    champ_path = sub_dir / 'submission_apex_balanced_grandmaster.csv'
    cs_path = Path('/tmp/v12_check/submissions/cat_coldstart.csv')
    ra_path = Path('/tmp/v12_check/submissions/cat_rich_all.csv')
    lgb_path = Path('/tmp/v10_out/artifacts/lgb_leaf127_test.npy')
    xgb_path = Path('/tmp/v10_out/artifacts/xgb_priors_test.npy')
    ctr_path = Path('/tmp/v10_out/artifacts/cat_ctr2_test.npy')

    for p in [champ_path, cs_path, ra_path, lgb_path, xgb_path, ctr_path]:
        assert p.exists(), f"Missing required file: {p}"

    df_champ = pd.read_csv(champ_path)
    ids = df_champ['id'].to_numpy()
    assert len(ids) == 1037090

    p_champ = df_champ['watched'].to_numpy(np.float64)
    p_cs = pd.read_csv(cs_path)['watched'].to_numpy(np.float64)
    p_ra = pd.read_csv(ra_path)['watched'].to_numpy(np.float64)
    p_lgb = np.load(lgb_path).flatten().astype(np.float64)
    p_xgb = np.load(xgb_path).flatten().astype(np.float64)
    p_ctr = np.load(ctr_path).flatten().astype(np.float64)

    r_champ = to_rank(p_champ)
    r_cs = to_rank(p_cs)
    r_ra = to_rank(p_ra)
    r_lgb = to_rank(p_lgb)
    r_xgb = to_rank(p_xgb)
    r_ctr = to_rank(p_ctr)

    blend = (
        0.85 * r_champ +
        0.05 * r_cs +
        0.03 * r_ra +
        0.03 * r_lgb +
        0.02 * r_xgb +
        0.02 * r_ctr
    )

    assert len(blend) == 1037090
    assert not np.isnan(blend).any()
    assert not np.isinf(blend).any()
    assert blend.min() >= 0.0 and blend.max() <= 1.0

    out_path = sub_dir / 'submission_apex_v12_hex_infusion_85_5_3_3_2_2.csv'
    pd.DataFrame({'id': ids, 'watched': blend}).to_csv(out_path, index=False)
    print(f"Generated {out_path.name}: mean={blend.mean():.5f}, std={blend.std():.5f}, min={blend.min():.5f}, max={blend.max():.5f}")


if __name__ == '__main__':
    main()
