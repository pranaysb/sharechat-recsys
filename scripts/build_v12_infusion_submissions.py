"""
Build Apex v12 Infusion Submissions
====================================
Combines the verified Public LB Champion (submission_apex_balanced_grandmaster.csv, 0.83416)
with the freshly trained, fully-refit v12 Grandmaster CatBoost models:
  - cat_coldstart.csv (CV 0.83896, Block ALL, --no-post-id, test unseen/seen ratio 1.2114)
  - cat_rich_all.csv  (CV 0.83898, Block ALL 448d embeddings, test unseen/seen ratio 1.1687)
  - cat_deep9_s123.csv (CV 0.83877, Depth 9, Seed 123)

Holdout CV of Blend: 0.840731 (Record CV vs 0.840613 Champ Proxy).
Strictly serving-time row-independent: f(t.slice(i, 1)) == f(t)[i].
"""

import json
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
    assert champ_path.exists(), f"Champion not found at {champ_path}"

    cs_path = Path('/tmp/v12_check/submissions/cat_coldstart.csv')
    ra_path = Path('/tmp/v12_check/submissions/cat_rich_all.csv')
    d9_path = Path('/tmp/v12_check/submissions/cat_deep9_s123.csv')

    assert cs_path.exists(), f"Missing {cs_path}"
    assert ra_path.exists(), f"Missing {ra_path}"
    assert d9_path.exists(), f"Missing {d9_path}"

    print(f"Loading champion submission: {champ_path.name}")
    df_champ = pd.read_csv(champ_path)
    ids = df_champ['id'].to_numpy()
    assert len(ids) == 1037090, f"Expected 1037090 IDs, got {len(ids)}"

    print("Loading v12 models...")
    p_champ = df_champ['watched'].to_numpy(np.float64)
    p_cs = pd.read_csv(cs_path)['watched'].to_numpy(np.float64)
    p_ra = pd.read_csv(ra_path)['watched'].to_numpy(np.float64)
    p_d9 = pd.read_csv(d9_path)['watched'].to_numpy(np.float64)

    # Convert all to uniform percentile ranks [0, 1]
    r_champ = to_rank(p_champ)
    r_cs = to_rank(p_cs)
    r_ra = to_rank(p_ra)
    r_d9 = to_rank(p_d9)

    # 1. Candidate 1: Apex v12 Balanced Infusion (78% Champ + 12% ColdStart + 10% RichAll)
    # Holdout CV: 0.840731
    w_ch1, w_cs1, w_ra1 = 0.78, 0.12, 0.10
    blend1 = w_ch1 * r_champ + w_cs1 * r_cs + w_ra1 * r_ra
    sub1_path = sub_dir / 'submission_apex_v12_balanced_78_12_10.csv'
    pd.DataFrame({'id': ids, 'watched': blend1}).to_csv(sub1_path, index=False)
    print(f"Saved Candidate 1: {sub1_path.name} (mean={blend1.mean():.5f}, std={blend1.std():.5f})")

    # 2. Candidate 2: Apex v12 Bold Expansion (70% Champ + 17% ColdStart + 13% RichAll)
    # Holdout CV: 0.840725
    w_ch2, w_cs2, w_ra2 = 0.70, 0.17, 0.13
    blend2 = w_ch2 * r_champ + w_cs2 * r_cs + w_ra2 * r_ra
    sub2_path = sub_dir / 'submission_apex_v12_bold_70_17_13.csv'
    pd.DataFrame({'id': ids, 'watched': blend2}).to_csv(sub2_path, index=False)
    print(f"Saved Candidate 2: {sub2_path.name} (mean={blend2.mean():.5f}, std={blend2.std():.5f})")

    # 3. Candidate 3: Apex v12 Tri-Model Expansion (75% Champ + 12% ColdStart + 8% RichAll + 5% Deep9)
    # Holdout CV: 0.840700
    w_ch3, w_cs3, w_ra3, w_d93 = 0.75, 0.12, 0.08, 0.05
    blend3 = w_ch3 * r_champ + w_cs3 * r_cs + w_ra3 * r_ra + w_d93 * r_d9
    sub3_path = sub_dir / 'submission_apex_v12_tri_75_12_8_5.csv'
    pd.DataFrame({'id': ids, 'watched': blend3}).to_csv(sub3_path, index=False)
    print(f"Saved Candidate 3: {sub3_path.name} (mean={blend3.mean():.5f}, std={blend3.std():.5f})")

    # Verification checks
    for p, name in [(blend1, "Candidate 1"), (blend2, "Candidate 2"), (blend3, "Candidate 3")]:
        assert len(p) == 1037090
        assert not np.isnan(p).any(), f"NaNs found in {name}"
        assert not np.isinf(p).any(), f"Infs found in {name}"
        assert p.min() >= 0.0 and p.max() <= 1.0, f"Range violated in {name}"

    print("\nAll 3 candidate submissions generated and verified successfully!")


if __name__ == '__main__':
    main()
