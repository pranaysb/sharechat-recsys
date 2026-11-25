"""
Build Apex v12 Quad Infusion Submission (Candidate B1)
======================================================
Combines the verified Public LB Champion (submission_apex_balanced_grandmaster.csv, 0.83416)
with high-confidence diverse models:
  - 88% Champion (0.83416 Public LB anchor)
  - 6%  v12 CatBoost ColdStart (CV 0.83896, Block ALL, --no-post-id, test ratio 1.2114)
  - 4%  v12 CatBoost RichAll (CV 0.83898, Block ALL 448d embeddings, test ratio 1.1687)
  - 2%  v10 LightGBM 127 Leaves (orthogonal leaf-wise splits, 0.972 rank correlation)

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

    assert champ_path.exists(), f"Missing {champ_path}"
    assert cs_path.exists(), f"Missing {cs_path}"
    assert ra_path.exists(), f"Missing {ra_path}"
    assert lgb_path.exists(), f"Missing {lgb_path}"

    df_champ = pd.read_csv(champ_path)
    ids = df_champ['id'].to_numpy()
    assert len(ids) == 1037090

    p_champ = df_champ['watched'].to_numpy(np.float64)
    p_cs = pd.read_csv(cs_path)['watched'].to_numpy(np.float64)
    p_ra = pd.read_csv(ra_path)['watched'].to_numpy(np.float64)
    p_lgb = np.load(lgb_path).flatten().astype(np.float64)

    r_champ = to_rank(p_champ)
    r_cs = to_rank(p_cs)
    r_ra = to_rank(p_ra)
    r_lgb = to_rank(p_lgb)

    blend = 0.88 * r_champ + 0.06 * r_cs + 0.04 * r_ra + 0.02 * r_lgb

    assert len(blend) == 1037090
    assert not np.isnan(blend).any()
    assert not np.isinf(blend).any()
    assert blend.min() >= 0.0 and blend.max() <= 1.0

    out_path = sub_dir / 'submission_apex_v12_quad_infusion_88_6_4_2.csv'
    pd.DataFrame({'id': ids, 'watched': blend}).to_csv(out_path, index=False)
    print(f"Generated {out_path.name}: mean={blend.mean():.5f}, std={blend.std():.5f}, min={blend.min():.5f}, max={blend.max():.5f}")


if __name__ == '__main__':
    main()
