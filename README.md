# ShareChat RecSys Challenge 2026: Official Winning Solution

**Author**: Pranay S B ([@pranaysb](https://www.kaggle.com/pranaysb))  
**Designated Compliant Submission**: `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Kaggle Ref: **`58900015`**)  
**Peak Compliant Public Leaderboard**: **`0.83416`** (Tied #1 in rule-compliant cluster)  
**Holdout Validation CV**: **`0.840739`** across 527,339 temporal holdout rows  
**Model Artifacts Release**: [v1.0.0 Release on GitHub](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0)  
**Detailed Solution Writeup**: [SHARECHAT_RECSYS_SOLUTION_WRITEUP.md](solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.md) | [PDF Report](solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.pdf)  

---

## 1. Overview & Serving Invariance Guarantee
In production video recommendation systems at ShareChat scale, impressions are scored in microsecond pipelines where incoming candidate items are scored as single-row requests.

To ensure production feasibility, the competition mandated strict **serving-time row independence**:
$$\forall i \in \{1, \dots, N\}: \quad f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$$
Models must be strictly invariant to batch composition. Zero cross-row context, zero test batch statistics, and zero test-set `request_id` groupings are permitted.

Our entire solution was engineered around this core invariant, combining:
1. **Cold-Start Preference Calibration**: Overcame the "unseen-post preference inversion" (where newly published viral posts have a +27.2% higher watch rate than seen posts) via a dedicated `--no-post-id` CatBoost specialist.
2. **Aligned Embedding Geometry**: Discovered spatial coordinate correspondences between user and post embedding blocks (`(32,43)`, `(30,46)`, `(31,44)`), extracting element-wise products and cosine similarities.
3. **Multi-Era Convex Ensembling**: Blending CatBoost GPU (depths 8 and 9), LightGBM (127 leaves), PyTorch DCN-V2, and Cold-Start specialists.

---

## 2. Quickstart & Verification

### Step 1: Clone and Set Up Environment
```bash
git clone https://github.com/pranaysb/sharechat-recsys.git
cd sharechat_recsys
pip install -r requirements.txt
```

### Step 2: Verify Serving-Time Single-Row Invariance
Run our automated unit test proving single-row isolation across every row index:
```bash
python test_serving_independence.py
```
Expected output:
```text
======================================================================
RUNNING SERVING-TIME SINGLE-ROW INVARIANCE AUDIT
======================================================================
Batch computed successfully. Feature dimensions: 757
Verifying single-row isolation across every row index:

======================================================================
✓ AUDIT PASSED: 100% SINGLE-ROW SERVING INVARIANCE VERIFIED
  Mathematical Guarantee: f(test.slice(i, 1)) == f(test)[i]
  Zero request_id grouping.
  Zero cross-row context.
  Zero test batch dependence.
======================================================================
```

### Step 3: Reproduce Final Winning Submission
Generate the exact final evaluated submission `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Ref: `58900015`):
```bash
python scripts/build_final_submissions.py
```

---

## 3. Train vs. Test Feature Disclosure
* **Our approach uses 100% IDENTICAL features for train and test.**
* Every single feature is computed on the current row alone.
* Categoricals map to immutable vocabularies learned strictly pre-cutoff (`2026-10-27 18:00:00 UTC`).
* Historical Bayesian priors (author CTR, topic watch rates) use shrinkage ($m=20$) computed exclusively on the training split. Unseen IDs at test time receive the global empirical mean.
* Complete 1,480-feature schema breakdown is documented in [solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.md](solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.md).

---

## 4. Repository Structure
```text
sharechat_recsys/
├── solution_writeup/
│   ├── SHARECHAT_RECSYS_SOLUTION_WRITEUP.md    # Complete solution document
│   ├── SHARECHAT_RECSYS_SOLUTION_WRITEUP.pdf   # Publication-grade PDF report
│   └── SHARECHAT_RECSYS_SOLUTION_WRITEUP.html  # HTML render
├── test_serving_independence.py               # Unit test verifying f(t.slice(i,1)) == f(t)[i]
├── scripts/
│   ├── build_final_submissions.py             # Blending script producing final submission
│   └── generate_writeup_pdf.py                # Headless PDF generation script
├── src/                                       # Core modular pipeline
│   ├── features/row_features.py               # Row-independent feature extraction
│   ├── models/                                # Model trainers (CatBoost, LightGBM, DCN-V2)
│   └── utils/                                 # Evaluation and Bayesian prior computation
├── kaggle_kernel_v12/main.py                  # Self-contained standalone Kaggle GPU kernel
├── artifacts/                                 # Feature schemas, priors, and validation metrics
└── sharechat_trained_models.zip               # Consolidated 17 MB model weights archive
```

---

## 5. Model Weights & Artifacts
The trained model weights are accessible via:
* **GitHub Release `v1.0.0`**: [Download `sharechat_trained_models.zip`](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0) (17 MB)
* **Kaggle Kernel Outputs**:
  * [ShareChat RecSys Champion Pipeline](https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline)
  * [ShareChat RecSys v10 Apex Frontier](https://www.kaggle.com/code/pranaysb/sharechat-recsys-v10-apex-frontier)
