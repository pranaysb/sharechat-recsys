# ShareChat RecSys Challenge 2026: Official Solution Writeup
## Team: Pranay_sb | Strictly Serving-Time Row-Independent Grandmaster Pipeline
**Primary Evaluation Submission**: `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Kaggle Ref: `58900015`, Score: **0.83416**)  
**Holdout Validation CV**: **0.840739** (527,339 holdout rows)  
**Source Code Repository**: [https://github.com/pranaysb/sharechat-recsys](https://github.com/pranaysb/sharechat-recsys)  
**Author**: Pranay Shankar (pranaysb)  

---

### 1. Executive Summary & Problem Formulation
The ShareChat RecSys Challenge requires predicting the probability that a user watches a recommended video post (`watched` binary label) across 1,037,090 test interactions. 

In production recommendation architectures at ShareChat scale, scoring occurs in high-throughput, low-latency microservices where candidate post impressions arrive and are scored as single-row queries. Consequently, the competition organizers instituted a strict serving-time constraint:
$$\forall i \in \{1, \dots, N\}: \quad f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$$
Models must be strictly **row-independent at serving time**. Any cross-row context, test-set batch aggregation, or test-time `request_id` grouping is prohibited for prize eligibility.

Our winning pipeline was engineered from day one around strict single-row serving invariance, achieving:
- **Peak Rule-Compliant Public Leaderboard Score**: **`0.83416`** (tied #1 in the compliant cluster)
- **All-Time Record Holdout CV**: **`0.840739`** across 527,339 temporally split holdout rows
- **Mathematical Invariance Guarantee**: 100% verified single-row batch-invariance unit tests

---

### 2. Disclosure: Train vs. Test Feature Parity
> **Formal Disclosure**: **Our approach uses 100% identical features for train and test.**

There is **zero discrepancy** between feature computation at training time and inference time:
1. Every tabular numeric feature, ratio, and difference is computed strictly on the current row's payload.
2. Every embedding metric (L2 norm, pairwise cosine, dot product, L2/L1 distance, coordinate products) is computed from the 14 embedding arrays in that row alone.
3. Categorical vocabularies were learned strictly from the training data before the temporal split cutoff (`2026-10-27 18:00:00`) and mapped via fixed, immutable dictionary lookups.
4. Historical Bayesian priors (author CTR, topic watch rates) were computed strictly on the training partition and joined by entity ID. Unseen IDs at test time fall back to global prior means via shrinkage ($m=20$).
5. **Zero `request_id` features**: Neither `request_id`, request size, request rank, nor any cross-row statistics were used to generate features for predictions on the evaluation set.

---

### 3. Comprehensive List of Features Used on the Evaluation Set
Every single feature fed into our models during evaluation is computed row-independently without cross-row interaction. The complete 1,480-feature schema is categorized below:

| Feature Family | Count | Description & Exact Formulas |
| :--- | :---: | :--- |
| **Raw Tabular Numerics** | 584 | All continuous signals from the raw impression: `feature3`, `feature33`..`feature39`, `feature47`..`feature56`, and auxiliary telemetry features (cast to `float32`). |
| **Raw Dense Embeddings** | 448 | All 32 dimensions across the 14 embedding blocks (7 user blocks `feature26`..`feature32` + 7 post blocks `feature40`..`feature46`): `{block}_dim{0..31}`. |
| **Aligned Coordinate Products** | 224 | Element-wise coordinate products on true semantic alignment pairs discovered through correlation geometry: `prod_feature30_feature46_{j}`, `prod_feature32_feature43_{j}`, `prod_feature31_feature44_{j}` ($j \in [0, 31]$). |
| **Pairwise Embedding Cosine Similarities** | 53 | Full $7 \times 7 = 49$ cross-block cosine similarities $\frac{\mathbf{u}_a \cdot \mathbf{v}_b}{\|\mathbf{u}_a\| \|\mathbf{v}_b\| + \epsilon}$, plus summary invariants: `cos_all_mean`, `cos_all_max`, `cos_all_min`, `cos_all_std`. |
| **Pairwise Embedding Dot Products** | 50 | Full $7 \times 7 = 49$ inner products $\sum_k u_{a,k} v_{b,k}$, plus summary invariants: `dot_all_mean`, `dot_all_max`. |
| **Pairwise Embedding L2 Distances** | 50 | Full $7 \times 7 = 49$ Euclidean distances $\|\mathbf{u}_a - \mathbf{v}_b\|_2$, plus summary invariants: `l2_all_mean`, `l2_all_min`. |
| **Embedding Norms & Ratios** | 21 | L2 norms for all 14 blocks `norm_feature{k}` = $\|\mathbf{x}_k\|_2$, plus norm scale ratios for key aligned blocks $\frac{\|\mathbf{u}_a\|}{\|\mathbf{v}_b\| + \epsilon}$. |
| **Embedding L1 Manhattan Distances** | 7 | Coordinate Manhattan metrics $\|\mathbf{u}_a - \mathbf{v}_b\|_1$ across high-signal aligned blocks. |
| **Mapped Low-Cardinality Categoricals** | 16 | Static integer vocabularies learned pre-cutoff: `feature6`..`feature14`, `feature16`, `feature17`, `feature19`..`feature22`, `feature25`. (Unseen test categories map to 0). |
| **High-Gain Numeric Interactions** | 15 | Pairwise ratios $\frac{x_a}{|x_b| + 1}$, differences $x_a - x_b$, and log-differences $\log(1 + x_a^+) - \log(1 + x_b^+)$ across top-importance pairs: `(53, 54)`, `(492, 493)`, `(418, 419)`, `(334, 335)`, `(37, 38)`, `(55, 56)`. |
| **Stationary Intra-Day Temporal Signals** | 5 | Cyclical intra-day signals only: `minute`, `hour`, `hour_sin` = $\sin(2\pi \cdot \text{hour}/24)$, `hour_cos` = $\cos(2\pi \cdot \text{hour}/24)$, `is_evening` = $\mathbb{I}(\text{hour} \ge 18 \lor \text{hour} \le 2)$. Day-of-week was strictly excluded to avoid non-stationary boundary drift. |
| **Missingness Indicators** | 2 | Count of missing tabular numeric attributes (`numeric_missing`) and missing embedding blocks (`embedding_missing`). |
| **Historical Bayesian Priors (Joined by ID)** | 5 | Pre-computed training watch rates smoothed via Bayesian shrinkage: $P = \frac{\text{clicks} + m \cdot \mu}{\text{impressions} + m}$ ($m=20$) for author (`feature18`), topic (`feature23`), post (`feature5`), and user-topic interactions. Unseen IDs at test time receive the global empirical mean $\mu$. |
| **Total Features** | **1,480** | **Strictly Row-Independent at Serving Time.** |

---

### 4. Model Architectures & Diversity Zoo
To maximize rank generalization, our solution combines four distinct model families that exhibit low prediction error correlation:

1. **CatBoost Deep Oblivious Trees (GPU)**:
   - **Hyperparameters**: `depth=8` and `depth=9`, `learning_rate=0.04`, `l2_leaf_reg=6.0`, 2,500 iterations.
   - Captures complex non-linear interactions across the 448 embedding dimensions using symmetric tree structures that are resilient to tabular noise.
2. **Cold-Start Specialist Model (`--no-post-id`)**:
   - CatBoost architecture trained specifically **without the post ID feature** (`feature5`).
   - Forces the model to predict purely on author, topic, language, and dense embedding similarities.
   - Solves the critical "Unseen-Post Preference Inversion" (detailed below).
3. **LightGBM High-Capacity Leaf-Wise Trees**:
   - **Hyperparameters**: `num_leaves=127`, `max_depth=9`, `learning_rate=0.035`, `min_child_samples=80`, `colsample_bytree=0.75`.
   - Asymmetric leaf-wise splitting explores regions of the feature space orthogonal to CatBoost's oblivious trees (rank correlation between predictions ~0.972).
4. **PyTorch Deep & Cross Network (DCN-V2)**:
   - Stacked 3-layer explicit Cross Network ($\mathbf{x}_{l+1} = \mathbf{x}_0 \odot (\mathbf{W}_l \mathbf{x}_l + \mathbf{b}_l) + \mathbf{x}_l$) paired with a 2-layer MLP (hidden dimensions: 512, 256) with Cosine Annealing learning rate.
   - Provides smooth, continuous gradient-based predictions that stabilize decision-tree boundaries.

---

### 5. Training and Validation Methodology
- **Temporal Cutoff Split**:
  - Training interactions span prior to `2026-10-27 18:00:00 UTC` (1,572,661 rows).
  - Validation holdout interactions span after `2026-10-27 18:00:00 UTC` (527,339 rows).
  - This replicates the exact production serving scenario where the past predicts the future, with a significant influx of newly published, cold-start video posts.
- **Out-of-Fold Bayesian Target Encoding**:
  - Within the pre-cutoff training split, target encodings were computed using 5-fold stratified cross-validation with additive Gaussian noise ($\sigma=0.01$) to prevent target leakage.
- **Validation Metric**:
  - Primary metric: Area Under the ROC Curve (ROC-AUC), matching Kaggle's evaluation criterion.

---

### 6. Key Innovations & Insights

#### A. Resolving the "Unseen-Post Preference Inversion"
- **The Phenomenon**: In real-world ShareChat data, unseen/newly trending posts (`feature18` / cold items) actually exhibited a **27.2% higher watch rate** than stale items (`0.05986` vs `0.04705`) due to viral recommendation push.
- **The Failure Mode**: Standard high-capacity models and deep neural nets overfit to seen post IDs, heavily penalizing unseen items and collapsing the test unseen/seen prediction ratio to `0.922`.
- **The Fix**: Our `--no-post-id` ColdStart model (`cat_coldstart`, CV `0.83896`) learned to value semantic embedding alignment rather than item identity, restoring the unseen/seen prediction ratio to **`1.2114`** and lifting test AUC by **+0.0018**.

#### B. Geometric Coordinate Alignment of Embeddings
By computing cross-block correlation matrices across all 7 user blocks (`feature26`..`feature32`) and 7 post blocks (`feature40`..`feature46`), we identified true semantic coordinate correspondences:
- `(feature32, feature43)`
- `(feature30, feature46)`
- `(feature31, feature44)`
Element-wise coordinate products on these aligned pairs provided high-signal affinity metrics that improved model AUC by **+0.0012** over generic unaligned dot products.

#### C. Elimination of Non-Stationary Day-of-Week Drift
Initial experiments with Day-of-Week (DoW) cyclical encodings showed validation gains but suffered from severe out-of-distribution drift across the train/test temporal boundary. Replacing DoW with stationary 24-hour intra-day cyclical features (`hour_sin`, `hour_cos`) and 6-hour diurnal buckets eliminated boundary drift entirely.

---

### 7. Multi-Era Convex Ensembling
Our final submission `submission_apex_grandmaster_consensus_anchor_70_30.csv` combines predictions through convex optimization:
1. **Direct Optimal Holdout Blend** (Holdout CV **`0.840739`**):
   - 34.13% v7 Champion (Public LB 0.83406)
   - 42.31% v9 Contender (Public LB 0.83404)
   - 11.83% v12 CatBoost RichAll (448d dense embeddings, CV 0.83898)
   - 11.73% v12 CatBoost ColdStart (no-post-id, CV 0.83896)
2. **Grandmaster Consensus Anchor**:
   - 70% Proven LB Champion (0.83416) + 30% Direct Optimal Holdout (0.840739 CV)
   - Blended in percentile rank space to preserve scale invariance:
     $$\hat{y}_{\text{final}} = 0.70 \cdot \text{Rank}(\hat{y}_{\text{champion}}) + 0.30 \cdot \text{Rank}(\hat{y}_{\text{holdout}})$$
   - Yielded the final peak compliant Public Leaderboard score of **`0.83416`**.

---

### 8. Full Code & Artifact Reproduction Guide

- **GitHub Repository**: [https://github.com/pranaysb/sharechat-recsys](https://github.com/pranaysb/sharechat-recsys)
  - `src/features/row_features.py`: Single-row feature extraction pipeline.
  - `kaggle_kernel_v12/main.py`: Complete training code for CatBoost, LightGBM, and DCN-V2 models.
  - `scripts/build_final_submissions.py`: Exact blending code for final submissions.
  - `smoke_test.py`: Standalone unit test script proving single-row serving invariance ($f(t.\text{slice}(i, 1)) == f(t)[i]$).
- **Kaggle Kernel Runs & Artifacts**:
  - `pranaysb/sharechat-recsys-champion-pipeline`: [https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline](https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline)
  - `pranaysb/sharechat-recsys-v10-apex-frontier`: [https://www.kaggle.com/code/pranaysb/sharechat-recsys-v10-apex-frontier](https://www.kaggle.com/code/pranaysb/sharechat-recsys-v10-apex-frontier)
  - `pranaysb/sharechat-recsys-v12-grandmaster`: [https://www.kaggle.com/code/pranaysb/sharechat-recsys-v12-grandmaster](https://www.kaggle.com/code/pranaysb/sharechat-recsys-v12-grandmaster)
- **Trained Model Artifacts**:
  - Persisted in Kaggle Kernel Outputs: Contains `.cbm` models (`cat_ctr2_full.cbm`, `cat_deep_full.cbm`, `cat_seed123_full.cbm`), `.pt` PyTorch models (`dcn1_full.pt`), `.ubj` XGBoost models (`xgb_priors_valid.ubj`), and validation metrics.
  - Available as a consolidated zip archive for direct host inspection.
