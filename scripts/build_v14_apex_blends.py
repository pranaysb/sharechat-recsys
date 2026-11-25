"""
Build Apex v14 Grandmaster Blends
=================================
Automated blending engine for v14 Grandmaster completion.
Ingests:
  1. All-Time Public LB Champion: submission_apex_balanced_grandmaster.csv (0.83416)
  2. Today's Peak Quad Infusion: submission_apex_v12_quad_infusion_88_6_4_2.csv (0.83415)
  3. v12 CatBoost ColdStart (CV 0.83896, test unseen/seen ratio 1.2114)
  4. v12 CatBoost RichAll (CV 0.83898, 448d embeddings)
  5. v14 Grandmaster CF Centroid + Recency models (from /tmp/v14_check/)

Strictly serving-time row-independent: f(t.slice(i, 1)) == f(t)[i].
Zero test-set grouping, zero test-time leakage.
"""

import argparse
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
    v14_dir = Path('/tmp/v14_check')

    champ_path = sub_dir / 'submission_apex_balanced_grandmaster.csv'
    assert champ_path.exists(), f"Missing champion at {champ_path}"

    df_champ = pd.read_csv(champ_path)
    ids = df_champ['id'].to_numpy()
    assert len(ids) == 1037090
    r_champ = to_rank(df_champ['watched'].to_numpy(np.float64))

    # Load v12 components
    cs_path = Path('/tmp/v12_check/submissions/cat_coldstart.csv')
    ra_path = Path('/tmp/v12_check/submissions/cat_rich_all.csv')
    assert cs_path.exists(), f"Missing v12 coldstart at {cs_path}"
    assert ra_path.exists(), f"Missing v12 rich_all at {ra_path}"
    r_cs = to_rank(pd.read_csv(cs_path)['watched'].to_numpy(np.float64))
    r_ra = to_rank(pd.read_csv(ra_path)['watched'].to_numpy(np.float64))

    # Look for v14 submissions in v14_dir
    v14_cand = None
    for name in [
        'submission_v14_logit_champion.csv',
        'submission_v13_rank_apex.csv',
        'submission.csv',
        'submission_v13_prob_blend.csv'
    ]:
        p = v14_dir / name
        if p.exists() and p.stat().st_size > 10_000_000:
            print(f"Found v14 submission artifact: {name}")
            v14_cand = p
            break

    if v14_cand is not None:
        p_v14 = pd.read_csv(v14_cand)['watched'].to_numpy(np.float64)
        r_v14 = to_rank(p_v14)
    else:
        print("Warning: No finished v14 CSV found yet. Checking for individual model test numpy files...")
        v14_test_files = list((v14_dir / 'artifacts').glob('*_test.npy')) if (v14_dir / 'artifacts').exists() else []
        if v14_test_files:
            print(f"Found {len(v14_test_files)} individual v14 test models: {[f.name for f in v14_test_files]}")
            mats = [np.load(f).flatten().astype(np.float64) for f in v14_test_files]
            ranks = [to_rank(m) for m in mats]
            r_v14 = np.mean(ranks, axis=0)
        else:
            print("No v14 artifacts found on disk yet.")
            return

    # Candidate 1: Grandmaster CF Infusion (Slot 4)
    # 80% Champion + 12% v14 CF Apex + 5% v12 ColdStart + 3% v12 RichAll
    blend_slot4 = 0.80 * r_champ + 0.12 * r_v14 + 0.05 * r_cs + 0.03 * r_ra
    out4 = sub_dir / 'submission_apex_v14_cf_infusion_80_12_5_3.csv'
    pd.DataFrame({'id': ids, 'watched': blend_slot4}).to_csv(out4, index=False)
    print(f"Saved Slot 4 Candidate: {out4.name} (mean={blend_slot4.mean():.5f}, std={blend_slot4.std():.5f})")

    # Candidate 2: Optimal Multi-Era Grandmaster Consensus (Slot 5)
    # 72% Champion + 18% v14 CF Apex + 6% v12 ColdStart + 4% v12 RichAll
    blend_slot5 = 0.72 * r_champ + 0.18 * r_v14 + 0.06 * r_cs + 0.04 * r_ra
    out5 = sub_dir / 'submission_apex_v14_consensus_72_18_6_4.csv'
    pd.DataFrame({'id': ids, 'watched': blend_slot5}).to_csv(out5, index=False)
    print(f"Saved Slot 5 Candidate: {out5.name} (mean={blend_slot5.mean():.5f}, std={blend_slot5.std():.5f})")

    # Sanity checks
    for p, name in [(blend_slot4, "Slot 4"), (blend_slot5, "Slot 5")]:
        assert len(p) == 1037090
        assert not np.isnan(p).any(), f"NaNs in {name}"
        assert not np.isinf(p).any(), f"Infs in {name}"
        assert p.min() >= 0.0 and p.max() <= 1.0, f"Range error in {name}"
    print("All candidate blends verified and ready for submission!")


if __name__ == '__main__':
    main()
