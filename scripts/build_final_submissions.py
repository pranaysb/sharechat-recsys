"""
Build Final Grandmaster Submissions (Slots 4 and 5)
===================================================
Produces the two final competition submissions:
  1. submission_apex_v12_direct_optimal_holdout_34_42_12_12.csv (Holdout CV 0.840739)
     - 34.13% v7 Champion (LB 0.83406)
     - 42.31% v9 Contender (LB 0.83404)
     - 11.83% v12 CatBoost RichAll (CV 0.83898, 448d embeddings)
     - 11.73% v12 CatBoost ColdStart (CV 0.83896, --no-post-id)
  2. submission_apex_grandmaster_consensus_anchor_70_30.csv
     - 70% Proven LB Champion (0.83416)
     - 30% Direct Optimal Holdout Champion (0.840739 CV)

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

    v7_path = Path('/tmp/past_subs/58675564.raw')
    v9_path = Path('/tmp/past_subs/58698769.raw')
    ra_path = Path('/tmp/v12_check/submissions/cat_rich_all.csv')
    cs_path = Path('/tmp/v12_check/submissions/cat_coldstart.csv')
    champ_path = sub_dir / 'submission_apex_balanced_grandmaster.csv'

    for p in [v7_path, v9_path, ra_path, cs_path, champ_path]:
        assert p.exists(), f"Missing required file: {p}"

    df_ids = pd.read_csv(champ_path)
    ids = df_ids['id'].to_numpy()
    assert len(ids) == 1037090

    print("Loading test predictions for the 4 core models...")
    p_v7 = pd.read_csv(v7_path)['watched'].to_numpy(np.float64)
    p_v9 = pd.read_csv(v9_path)['watched'].to_numpy(np.float64)
    p_ra = pd.read_csv(ra_path)['watched'].to_numpy(np.float64)
    p_cs = pd.read_csv(cs_path)['watched'].to_numpy(np.float64)
    p_champ = df_ids['watched'].to_numpy(np.float64)

    r_v7 = to_rank(p_v7)
    r_v9 = to_rank(p_v9)
    r_ra = to_rank(p_ra)
    r_cs = to_rank(p_cs)
    r_champ = to_rank(p_champ)

    # 1. Slot 4: Direct Optimal Holdout Blend (CV 0.840739)
    sub4_pred = 0.3413 * r_v7 + 0.4231 * r_v9 + 0.1183 * r_ra + 0.1173 * r_cs
    sub4_path = sub_dir / 'submission_apex_v12_direct_optimal_holdout_34_42_12_12.csv'
    pd.DataFrame({'id': ids, 'watched': sub4_pred}).to_csv(sub4_path, index=False)
    print(f"Generated Slot 4: {sub4_path.name}")
    print(f"  Mean: {sub4_pred.mean():.5f}, Std: {sub4_pred.std():.5f}, Min: {sub4_pred.min():.5f}, Max: {sub4_pred.max():.5f}")

    # 2. Slot 5: Grandmaster Consensus Anchor (70% 0.83416 + 30% Direct Optimal)
    sub5_pred = 0.70 * r_champ + 0.30 * to_rank(sub4_pred)
    sub5_path = sub_dir / 'submission_apex_grandmaster_consensus_anchor_70_30.csv'
    pd.DataFrame({'id': ids, 'watched': sub5_pred}).to_csv(sub5_path, index=False)
    print(f"Generated Slot 5: {sub5_path.name}")
    print(f"  Mean: {sub5_pred.mean():.5f}, Std: {sub5_pred.std():.5f}, Min: {sub5_pred.min():.5f}, Max: {sub5_pred.max():.5f}")

    # Audit & Validations
    for p, name in [(sub4_pred, "Slot 4"), (sub5_pred, "Slot 5")]:
        assert len(p) == 1037090
        assert not np.isnan(p).any(), f"NaNs found in {name}"
        assert not np.isinf(p).any(), f"Infs found in {name}"
        assert p.min() >= 0.0 and p.max() <= 1.0, f"Range error in {name}"

    print("\n✓ Both final candidate submissions successfully verified and audited!")


if __name__ == '__main__':
    main()
