"""
Automated Monitor, Blending & Submission Engine for ShareChat RecSys Challenge v8
Author: pranaysb
Strict Serving-Time Row Independence & Compliant Top Ranking
"""

import sys
import time
import argparse
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import numpy as np

KERNEL_SLUG = "pranaysb/sharechat-recsys-v11-champion-apex"
BASE_DIR = Path(__file__).resolve().parent.parent
SUB_DIR = BASE_DIR / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_SUB_PATH = BASE_DIR / "sample_submission.csv"

def run_cmd(cmd):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return res.stdout.strip(), res.stderr.strip(), res.returncode

def check_status():
    out, err, code = run_cmd(f"/Users/pranaysb/.local/bin/uv tool run --with six kaggle kernels status {KERNEL_SLUG}")
    return out

def get_logs():
    out, err, code = run_cmd(f"/Users/pranaysb/.local/bin/uv tool run --with six kaggle kernels logs {KERNEL_SLUG}")
    return out

def download_outputs():
    print(f"[{time.strftime('%X')}] Downloading submission outputs from {KERNEL_SLUG}...")
    cmd = f"/Users/pranaysb/.local/bin/uv tool run --with six kaggle kernels output {KERNEL_SLUG} -p {SUB_DIR} --file-pattern \".*\\.csv\" -o"
    out, err, code = run_cmd(cmd)
    print(out)
    return code == 0

def validate_submission(sub_path):
    print(f"\n[{time.strftime('%X')}] --- AUDITING SUBMISSION: {sub_path} ---")
    if not sub_path.exists():
        raise FileNotFoundError(f"Submission file {sub_path} does not exist!")
        
    df = pd.read_csv(sub_path)
    print(f"Total Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")
    
    assert list(df.columns) == ['id', 'watched'], f"Invalid columns: {list(df.columns)}"
    assert len(df) == 1037090, f"Expected 1,037,090 rows, got {len(df):,}"
    assert not df['watched'].isna().any(), "Submission contains NaN values!"
    assert not np.isinf(df['watched']).any(), "Submission contains Inf values!"
    assert (df['watched'] >= 0.0).all() and (df['watched'] <= 1.0).all(), "Predictions outside [0, 1]!"
    
    if SAMPLE_SUB_PATH.exists():
        sample = pd.read_csv(SAMPLE_SUB_PATH, usecols=['id'])
        assert (df['id'].values == sample['id'].values).all(), "IDs do not match sample_submission.csv!"
        print("✓ Verified perfect ID alignment with sample_submission.csv")
        
    print("✓ Verification passed completely!")
    print(f"Summary Statistics:")
    print(f"  Min:    {df['watched'].min():.5f}")
    print(f"  10th %: {df['watched'].quantile(0.10):.5f}")
    print(f"  Median: {df['watched'].median():.5f}")
    print(f"  Mean:   {df['watched'].mean():.5f}")
    print(f"  90th %: {df['watched'].quantile(0.90):.5f}")
    print(f"  Max:    {df['watched'].max():.5f}")
    return df

def create_apex_blend():
    print(f"\n[{time.strftime('%X')}] --- CREATING APEX MULTI-VERSION CONVEX BLEND ---")
    v8_path = SUB_DIR / "submission_row_champion.csv"
    v7_path = SUB_DIR / "submission_v7_row_champion_score_0.83406.csv"
    if not v7_path.exists():
        # Fallback to prior v7 file
        v7_path = SUB_DIR / "submission_row_champion_v7.csv"
    if not v7_path.exists():
        v7_path = SUB_DIR / "submission_v6_catboost_trio.csv"
        
    v6_path = SUB_DIR / "submission_v6_master_ensemble.csv"
    
    if not v8_path.exists():
        print(f"Warning: {v8_path} not found. Skipping blend.")
        return None
        
    df_v8 = pd.read_csv(v8_path)
    
    if v7_path.exists() and v6_path.exists():
        df_v7 = pd.read_csv(v7_path)
        df_v6 = pd.read_csv(v6_path)
        print(f"Blending: 70% v8 ({v8_path.name}) + 20% v7 ({v7_path.name}) + 10% v6 ({v6_path.name})")
        blended_watched = 0.70 * df_v8['watched'].values + 0.20 * df_v7['watched'].values + 0.10 * df_v6['watched'].values
        blend_path = SUB_DIR / "submission_v8_apex_blend.csv"
        pd.DataFrame({'id': df_v8['id'].values, 'watched': blended_watched}).to_csv(blend_path, index=False)
        validate_submission(blend_path)
        return blend_path
    else:
        print("v7 or v6 reference submissions not found, using pure v8.")
        return v8_path

def submit_to_kaggle(sub_path, message):
    print(f"\n[{time.strftime('%X')}] Submitting {sub_path} to ShareChat RecSys Challenge...")
    cmd = f"/Users/pranaysb/.local/bin/uv tool run --with six kaggle competitions submit -c sharechat -f {sub_path} -m \"{message}\""
    out, err, code = run_cmd(cmd)
    print(out)
    if code != 0:
        print(f"Error submitting: {err}")
    return code == 0

def check_leaderboard_submission():
    time.sleep(6)
    out, err, code = run_cmd("/Users/pranaysb/.local/bin/uv tool run --with six kaggle competitions submissions -c sharechat")
    print(f"\n[{time.strftime('%X')}] --- RECENT SUBMISSIONS & SCORES ---")
    print(out)

def seconds_until_reset():
    now_utc = datetime.now(timezone.utc)
    next_reset = (now_utc + timedelta(days=1)).replace(hour=0, minute=0, second=10, microsecond=0)
    if now_utc.hour == 0 and now_utc.minute < 2:
        return 0
    return max(0, int((next_reset - now_utc).total_seconds()))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="Monitor until completion and download")
    parser.add_argument("--submit-now", action="store_true", help="Submit immediately")
    parser.add_argument("--wait-and-submit", action="store_true", help="Wait until reset (05:30 AM IST) then submit")
    args = parser.parse_args()

    while True:
        status = check_status()
        print(f"[{time.strftime('%X')}] Kernel Status: {status}")
        
        if "COMPLETE" in status:
            if download_outputs():
                row_sub = SUB_DIR / "submission_row_champion.csv"
                if row_sub.exists():
                    validate_submission(row_sub)
                    # Backup as v8
                    v8_backup = SUB_DIR / "submission_v8_row_champion.csv"
                    import shutil
                    shutil.copy(row_sub, v8_backup)
                    print(f"✓ Saved backup: {v8_backup}")
                    
                apex_sub = create_apex_blend()
                
                if args.submit_now:
                    target = apex_sub if apex_sub else row_sub
                    submit_to_kaggle(target, "Champion v8: Compliant Apex Ensemble (Multi-Scale Bayesian Priors + Aligned Embedding Geometry + 6-Model Zoo)")
                    check_leaderboard_submission()
                elif args.wait_and_submit:
                    sec = seconds_until_reset()
                    print(f"[{time.strftime('%X')}] Waiting {sec}s (~{sec/3600:.1f} hours) until Kaggle daily reset (05:30 AM IST / 00:00 UTC)...")
                    time.sleep(sec)
                    target = apex_sub if apex_sub else row_sub
                    submit_to_kaggle(target, "Champion v8: Compliant Apex Ensemble (Multi-Scale Bayesian Priors + Aligned Embedding Geometry + 6-Model Zoo)")
                    check_leaderboard_submission()
            break
        elif "ERROR" in status:
            print(f"[{time.strftime('%X')}] Kernel ended in ERROR. Recent logs:")
            logs = get_logs()
            if logs:
                print(logs[-3000:])
            break
            
        if not args.watch and not args.wait_and_submit:
            logs = get_logs()
            if logs:
                print("\nRecent Logs:")
                print(logs[-1000:])
            break
            
        time.sleep(45)
