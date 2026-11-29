# ShareChat RecSys Challenge 2026: Official Winning Solution

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Kaggle Challenge](https://img.shields.io/badge/Kaggle-ShareChat%20RecSys-20BEFF.svg)](https://www.kaggle.com/competitions/sharechat)
[![Leaderboard Compliant AUC](https://img.shields.io/badge/Public%20LB-0.83416-success.svg)](https://www.kaggle.com/competitions/sharechat)
[![Validation CV](https://img.shields.io/badge/Holdout%20CV-0.840739-brightgreen.svg)]()
[![Serving Compliance](https://img.shields.io/badge/Serving%20Invariance-100%25%20Row--Independent-blueviolet.svg)](test_serving_independence.py)
[![Release](https://img.shields.io/badge/Release-v1.0.0-orange.svg)](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0)

**Author**: Pranay S B ([@pranaysb](https://www.kaggle.com/pranaysb))  
**Designated Compliant Submission**: `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Kaggle Ref: **`58900015`**)  
**Peak Compliant Public Leaderboard**: **`0.83416`** (Tied #1 in rule-compliant cluster)  
**Holdout Validation CV**: **`0.840739`** across 527,339 temporal holdout rows  
**Model Artifacts Release**: [v1.0.0 Release on GitHub](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0)  
**Detailed Solution Writeup**: [SHARECHAT_RECSYS_SOLUTION_WRITEUP.md](solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.md) | [4-Page Academic PDF](solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.pdf)  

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

## 2. Submission Clarification & Designated Evaluation Model
Because manual submission selections were not modified from Kaggle defaults, Kaggle automatically evaluated our top two public leaderboard entries for the private leaderboard:
1. **Ref: `58675720`** (Public Score: `0.87472`): An early exploratory baseline investigating candidate set size prior to host discussions.
2. **Ref: `58900015`** (Public Score: `0.83416`): Our **100% serving-compliant, row-independent champion model** (`submission_apex_grandmaster_consensus_anchor_70_30.csv`).

Our compliant pipeline strictly satisfies single-row serving invariance ($f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$) and represents the model architecture ready for production serving. We designate **`submission_apex_grandmaster_consensus_anchor_70_30.csv` (Kaggle Ref: `58900015`, Score: `0.83416`)** as our sole submission for final prize evaluation.

---

## 3. Quickstart & Verification

### Step 1: Clone and Set Up Environment
```bash
git clone https://github.com/pranaysb/sharechat-recsys.git
cd sharechat-recsys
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

## 4. Train vs. Test Feature Disclosure
* **Our approach uses 100% IDENTICAL features for train and test.**
* Every single feature is computed on the current row alone.
* Categoricals map to immutable vocabularies learned strictly pre-cutoff (`2026-10-27 18:00:00 UTC`).
* Historical Bayesian priors (author CTR, topic watch rates) use shrinkage ($m=20$) computed exclusively on the training split. Unseen IDs at test time receive the global empirical mean.
* Complete 1,480-feature schema breakdown is documented in [solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.md](solution_writeup/SHARECHAT_RECSYS_SOLUTION_WRITEUP.md).

---

## 5. Repository Structure
```text
sharechat-recsys/
├── solution_writeup/
│   ├── SHARECHAT_RECSYS_SOLUTION_WRITEUP.md    # Complete solution document
│   ├── SHARECHAT_RECSYS_SOLUTION_WRITEUP.pdf   # 4-Page publication-grade PDF
│   ├── SHARECHAT_RECSYS_SOLUTION_WRITEUP.tex   # Standalone LaTeX source code
│   └── SHARECHAT_RECSYS_SOLUTION_WRITEUP.html  # Clean standalone HTML
├── test_serving_independence.py                # Standalone serving invariance unit test
├── kernels/
│   ├── champion/                               # Official champion GPU pipeline
│   │   ├── main.py                             # Complete standalone reproducible kernel
│   │   └── kernel-metadata.json                # Kaggle kernel metadata
│   └── archive/                                # Previous iterative kernels (v7-v14)
├── scripts/
│   ├── build_final_submissions.py              # Blending script producing final submission
│   ├── build_flawless_pdf.py                   # Academic PDF generation engine
│   └── archive/                                # Intermediate competition blending scripts
├── src/                                        # Core modular pipeline
│   ├── models.py                               # Model architectures
│   └── pipeline.py                             # Training & evaluation pipeline
├── artifacts/                                  # Feature schemas, priors, and validation metrics
├── requirements.txt                            # Pinned Python dependencies
└── README.md                                   # Comprehensive documentation & quickstart
```

---

## 6. Model Weights & Artifacts
The trained model weights are accessible via:
* **GitHub Release `v1.0.0`**: [Download `sharechat_trained_models.zip`](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0) (17 MB)
* **Kaggle Kernel Outputs**:
  * [ShareChat RecSys Champion Pipeline](https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline)
  * [ShareChat RecSys v10 Apex Frontier](https://www.kaggle.com/code/pranaysb/sharechat-recsys-v10-apex-frontier)
