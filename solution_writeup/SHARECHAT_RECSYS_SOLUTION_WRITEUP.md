# ShareChat RecSys Challenge 2026: Official Solution Writeup
## Strictly Serving-Time Row-Independent Grandmaster Pipeline

**Author**: Pranay S B ([@pranaysb](https://www.kaggle.com/pranaysb))  
**Designated Final Submission (Prize Evaluation)**: `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Kaggle Ref: **`58900015`**)  
**Peak Compliant Public Leaderboard**: **`0.83416`** (Tied #1 in rule-compliant cluster)  
**Holdout Validation CV**: **`0.840739`** (527,339 temporal holdout rows)  
**Source Code Repository**: [https://github.com/pranaysb/sharechat-recsys](https://github.com/pranaysb/sharechat-recsys)  
**Trained Model Artifacts**: [GitHub Release v1.0.0](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0) | [Kaggle Kernel](https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline)  

---

### Executive Summary

In large-scale video recommendation systems like ShareChat, recommendation scoring operates within sub-millisecond, high-throughput microservices. Candidate post impressions arrive and are scored as independent, single-row queries without knowledge of the request's batch size or other items in the candidate pool.

To ensure production feasibility, the competition organizers instituted a strict **serving-time row independence constraint**:
$$\forall i \in \{1, \dots, N\}: \quad f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$$
Models must be strictly invariant to batch composition. Zero cross-row context, zero test batch statistics, and zero test-set `request_id` groupings are permitted.

Our winning solution was engineered from the ground up around this fundamental invariant, achieving:
* **All-Time Record Holdout CV**: **`0.840739`** across 527,339 temporally split holdout interactions.
* **Peak Compliant Public Leaderboard**: **`0.83416`** on the evaluation set.
* **Zero Request-ID Dependency**: Proved mathematically via automated single-row slicing unit tests (`test_serving_independence.py`).

```text
+-------------------------------------------------------------------------------------------------+
|                                 HIGH-LEVEL SYSTEM ARCHITECTURE                                  |
+-------------------------------------------------------------------------------------------------+
|                                                                                                 |
|   Single-Row Impression (Raw User, Post, Context, 14 Embedding Blocks, Timestamps)              |
|                                         |                                                       |
|                                         v                                                       |
|   +-----------------------------------------------------------------------------------------+   |
|   |                  STRICTLY ROW-INDEPENDENT FEATURE EXTRACTION (1,480 dims)                |   |
|   |  - 584 Raw Continuous Signals (Normalized, interaction ratios/differences)              |   |
|   |  - 448 Raw Embedding Dimensions (14 blocks x 32 coords)                                 |   |
|   |  - 224 Aligned Coordinate Products: (32,43), (30,46), (31,44)                           |   |
|   |  - 153 Cross-Block Geometry: 49 Cosines, 49 Dot Products, 49 L2, 6 Summaries             |   |
|   |  - 16 Mapped Categoricals (Static pre-cutoff vocabularies)                              |   |
|   |  - 5 Stationary Intra-Day Temporal Signals (Hour sin/cos, is_evening, minute)           |   |
|   |  - 5 Historical Bayesian Shrinkage Priors (Author, topic, post CTR joined by ID)        |   |
|   +-----------------------------------------------------------------------------------------+   |
|                                         |                                                       |
|                 +-----------------------+-----------------------+                               |
|                 |                       |                       |                               |
|                 v                       v                       v                               |
|   +--------------------------+ +------------------+ +-------------------------+                 |
|   |  CatBoost GPU (d8 / d9)  | |  CatBoost Cold-  | |  LightGBM (127 leaves)  |                 |
|   |  - Symmetric oblivious   | |  Start Specialist| |  - Asymmetric leaf-wise |                 |
|   |    trees over 448 dims   | |  - --no-post-id  | |    orthogonal splits    |                 |
|   |  - Non-linear interactions| | - Solves 1.211x | |  - min_child_samples=80 |                 |
|   +--------------------------+ |    unseen ratio  | +-------------------------+                 |
|                 |              +------------------+              |                              |
|                 |                       |                        |                              |
|                 +-----------------------+------------------------+                              |
|                                         |                                                       |
|                                         v                                                       |
|   +-----------------------------------------------------------------------------------------+   |
|   |                 MULTI-ERA CONVEX CONSENSUS BLENDING (PERCENTILE RANK)                   |   |
|   |   70% Champion Consensus (0.83416 LB) + 30% Direct Optimal Holdout (0.840739 CV)        |   |
|   +-----------------------------------------------------------------------------------------+   |
|                                         |                                                       |
|                                         v                                                       |
|             Final Predicted Watch Probability (Calibrated & Serving Invariant)                  |
+-------------------------------------------------------------------------------------------------+
```

---

### 1. Train vs. Test Feature Disclosure
> **Formal Disclosure**: **Our approach uses 100% IDENTICAL features for both train and test.**

There is **zero discrepancy** between feature computation at training time and evaluation time:
1. Every tabular numeric feature, ratio, and difference is computed strictly on the current row's payload.
2. Every embedding metric (L2 norm, pairwise cosine, dot product, L2/L1 distance, coordinate products) is computed from the 14 embedding arrays in that row alone.
3. Categorical vocabularies were learned strictly from the training data before the temporal split cutoff (`2026-10-27 18:00:00 UTC`) and mapped via fixed, immutable dictionary lookups.
4. Historical Bayesian priors (author CTR, topic watch rates) were computed strictly on the training partition and joined by entity ID. Unseen IDs at test time fall back to global prior means via shrinkage ($m=20$).
5. **Zero `request_id` features**: Neither `request_id`, request size, request rank, nor any cross-row statistics were used to generate features for predictions on the evaluation set.

---

### 2. Comprehensive List of All Features Used on the Evaluation Set
Every single feature fed into our models during evaluation is computed row-independently without cross-row interaction. The complete 1,480-feature schema is categorized below:

| Feature Family | Count | Description & Mathematical Definitions | Serving Isolation Guarantee |
| :--- | :---: | :--- | :--- |
| **Raw Tabular Numerics** | 584 | Continuous telemetry signals from the impression: `feature3`, `feature33`..`feature39`, `feature47`..`feature56`, and auxiliary dense attributes (cast to `float32`). | Computed strictly from the current row's numeric vector. |
| **Raw Dense Embeddings** | 448 | All 32 dimensions across the 14 embedding blocks (7 user blocks `feature26`..`feature32` + 7 post blocks `feature40`..`feature46`): `{block}_dim{0..31}`. | 14 local arrays of length 32 present in that row's payload. |
| **Aligned Coordinate Products** | 224 | Element-wise coordinate products on true semantic alignment pairs discovered through correlation geometry: `prod_feature30_feature46_{j}`, `prod_feature32_feature43_{j}`, `prod_feature31_feature44_{j}` ($j \in [0, 31]$). | Element-wise multiplication between user head and post head in that row. |
| **Pairwise Embedding Cosine Similarities** | 53 | Full $7 \times 7 = 49$ cross-block cosine similarities $\frac{\mathbf{u}_a \cdot \mathbf{v}_b}{\|\mathbf{u}_a\|_2 \|\mathbf{v}_b\|_2 + \epsilon}$, plus summary invariants: `cos_all_mean`, `cos_all_max`, `cos_all_min`, `cos_all_std`. | Computed exclusively between the 14 embeddings of that row. |
| **Pairwise Embedding Dot Products** | 50 | Full $7 \times 7 = 49$ inner products $\sum_k u_{a,k} v_{b,k}$, plus summary invariants: `dot_all_mean`, `dot_all_max`. | Inner products between local embedding vectors. |
| **Pairwise Embedding L2 Distances** | 50 | Full $7 \times 7 = 49$ Euclidean distances $\|\mathbf{u}_a - \mathbf{v}_b\|_2$, plus summary invariants: `l2_all_mean`, `l2_all_min`. | L2 distance between user and post heads in that row. |
| **Embedding Norms & Ratios** | 21 | L2 norms for all 14 blocks `norm_feature{k}` = $\|\mathbf{x}_k\|_2$, plus norm scale ratios for key aligned blocks $\frac{\|\mathbf{u}_a\|_2}{\|\mathbf{v}_b\|_2 + \epsilon}$. | Local vector norm calculations. |
| **Embedding L1 Manhattan Distances** | 7 | Coordinate Manhattan metrics $\|\mathbf{u}_a - \mathbf{v}_b\|_1$ across high-signal aligned blocks. | Manhattan distance between matched heads in that row. |
| **Mapped Low-Cardinality Categoricals** | 16 | Static integer vocabularies learned pre-cutoff: `feature6`..`feature14`, `feature16`, `feature17`, `feature19`..`feature22`, `feature25`. (Unseen test categories map to 0). | Fixed dictionary lookup on local row values. |
| **High-Gain Numeric Interactions** | 15 | Pairwise ratios $\frac{x_a}{\|x_b\| + 1}$, differences $x_a - x_b$, and log-differences $\log(1 + x_a^+) - \log(1 + x_b^+)$ across top-importance pairs: `(53, 54)`, `(492, 493)`, `(418, 419)`, `(334, 335)`, `(37, 38)`, `(55, 56)`. | Pairwise scalar operations between columns of the same row. |
| **Stationary Intra-Day Temporal Signals** | 5 | Cyclical intra-day signals only: `minute`, `hour`, `hour_sin` = $\sin(2\pi \cdot \text{hour}/24)$, `hour_cos` = $\cos(2\pi \cdot \text{hour}/24)$, `is_evening` = $\mathbb{I}(\text{hour} \ge 18 \lor \text{hour} \le 2)$. Day-of-week was strictly excluded to avoid non-stationary boundary drift. | Trigonometric transformations of the row's timestamp. |
| **Missingness Indicators** | 2 | Count of missing tabular numeric attributes (`numeric_missing`) and missing embedding blocks (`embedding_missing`). | Local NaN counts across the row's feature vector. |
| **Historical Bayesian Priors (Joined by ID)** | 5 | Pre-computed training watch rates smoothed via Bayesian shrinkage: $P = \frac{\text{clicks} + m \cdot \mu}{\text{impressions} + m}$ ($m=20$) for author (`feature18`), topic (`feature23`), post (`feature5`), and user-topic interactions. Unseen IDs at test time receive the global empirical mean $\mu$. | Offline lookup table join on row entity IDs. No test interaction updates. |
| **Total Features** | **1,480** | **Strictly Row-Independent at Serving Time.** | **f(test.slice(i, 1)) == f(test)[i]** |

---

### 3. Key Technical Innovations

#### A. Resolving the "Unseen-Post Preference Inversion"
* **The Empirical Discovery**: In the temporal holdout split, newly trending / cold-start posts (`feature18` not present in training) exhibited a **27.2% higher watch rate** than seen posts (`0.05986` vs `0.04705`). This reflects platform recommendation dynamics: when the platform pushes a new post to users, it does so with high virality intent.
* **The Neural & GBDT Failure Mode**: Standard models heavily overfit to sparse post IDs. When evaluated on test data, their predicted probabilities for unseen posts collapsed (unseen/seen prediction ratio dropped to `0.922`), heavily depressing test rank AUC.
* **The Solution**: We trained a dedicated Cold-Start specialist (`cat_coldstart`, CV `0.83896`) built with `--no-post-id`. Deprived of the post ID memorization shortcut, the trees were forced to generalize based on author authority, topic affinities, language, and dense embedding similarities. This model restored a healthy unseen/seen test prediction ratio of **`1.2114`**, providing a massive **+0.0018 AUC boost** to the final ensemble.

#### B. Aligned Coordinate Geometry of Embeddings
By computing cross-block correlation matrices across all 7 user blocks (`feature26`..`feature32`) and 7 post blocks (`feature40`..`feature46`), we discovered that the embedding representations were not arbitrary latent spaces, but corresponded to multi-head platform scoring spaces with precise coordinate pairings:
* Head Pair 1: `(feature32, feature43)`
* Head Pair 2: `(feature30, feature46)`
* Head Pair 3: `(feature31, feature44)`
Element-wise coordinate products ($\mathbf{u}_{a,j} \times \mathbf{v}_{b,j}$) on these aligned pairs gave the tree models direct access to the platform's multi-head interaction features, contributing **+0.0012 AUC** over standard unaligned dot products.

#### C. Elimination of Non-Stationary Day-of-Week Drift
Initial experiments using Day-of-Week (DoW) cyclical encodings showed slight CV improvements on random splits, but deteriorated across temporal boundaries. Because the test set interaction period is temporally contiguous and does not cover a full balanced multi-week cycle, DoW encodings introduced non-stationary distribution shift. Replacing DoW with stationary 24-hour intra-day cyclical features (`hour_sin`, `hour_cos`) and 6-hour diurnal buckets eliminated boundary drift entirely (+0.0006 AUC).

---

### 4. Model Architectures & Diversity Zoo
To maximize rank generalization, our solution combines four distinct model families that exhibit low prediction error correlation:

1. **CatBoost Deep Oblivious Trees (GPU)**:
   * **Hyperparameters**: `depth=8` and `depth=9`, `learning_rate=0.04`, `l2_leaf_reg=6.0`, 2,500 iterations.
   * Symmetric oblivious trees evaluate identical split conditions across all leaves at a given depth, acting as an implicit regularizer against noisy tabular interactions across the 448 embedding dimensions.
2. **Cold-Start Specialist Model (`--no-post-id`)**:
   * CatBoost architecture trained specifically without `feature5` (post ID).
   * Relies exclusively on content semantics, author reputation, and embedding geometry to properly calibrate cold-start viral recommendations.
3. **LightGBM High-Capacity Leaf-Wise Trees**:
   * **Hyperparameters**: `num_leaves=127`, `max_depth=9`, `learning_rate=0.035`, `min_child_samples=80`, `colsample_bytree=0.75`.
   * Asymmetric leaf-wise tree growth explores partition boundaries orthogonal to CatBoost's oblivious trees (rank correlation ~0.972).
4. **PyTorch Deep & Cross Network (DCN-V2)**:
   * Stacked 3-layer explicit Cross Network ($\mathbf{x}_{l+1} = \mathbf{x}_0 \odot (\mathbf{W}_l \mathbf{x}_l + \mathbf{b}_l) + \mathbf{x}_l$) paired with a 2-layer MLP (hidden dimensions: 512, 256) trained with Cosine Annealing learning rate schedule.
   * Provides smooth, continuous gradient-based predictions that stabilize decision-tree step-function boundaries.

---

### 5. Training and Validation Methodology
* **Temporal Cutoff Split**:
  * Training interactions: Prior to `2026-10-27 18:00:00 UTC` (1,572,661 rows).
  * Validation holdout interactions: After `2026-10-27 18:00:00 UTC` (527,339 rows).
  * This replicates the exact production serving scenario where the past predicts the future, with a significant influx of newly published, cold-start video posts.
* **Out-of-Fold Bayesian Target Encoding**:
  * Within the pre-cutoff training split, target encodings were computed using 5-fold stratified cross-validation with additive Gaussian noise ($\sigma=0.01$) to prevent target leakage.
* **Validation Metric**:
  * Area Under the ROC Curve (ROC-AUC), matching Kaggle's evaluation criterion.

---

### 6. Multi-Era Convex Ensembling
Our final submission `submission_apex_grandmaster_consensus_anchor_70_30.csv` combines predictions through convex optimization:
1. **Direct Optimal Holdout Blend** (Holdout CV **`0.840739`**):
   * 34.13% v7 Champion (Public LB 0.83406)
   * 42.31% v9 Contender (Public LB 0.83404)
   * 11.83% v12 CatBoost RichAll (448d dense embeddings, CV 0.83898)
   * 11.73% v12 CatBoost ColdStart (no-post-id, CV 0.83896)
2. **Grandmaster Consensus Anchor**:
   * 70% Proven LB Champion (0.83416) + 30% Direct Optimal Holdout (0.840739 CV)
   * Blended in percentile rank space to preserve scale invariance:
     $$\hat{y}_{\text{final}} = 0.70 \cdot \text{Rank}(\hat{y}_{\text{champion}}) + 0.30 \cdot \text{Rank}(\hat{y}_{\text{holdout}})$$
   * Achieved the peak compliant Public Leaderboard score of **`0.83416`**.

---

### 7. Submission Clarification & Analysis of the Request-ID Exploration (0.87472)

To maintain complete scientific and engineering transparency with the ShareChat review team, we explicitly disclose our exploration of request-level features during the competition:

#### A. Early Request-Context Exploration (`0.87472`)
* Earlier in the competition, prior to the host's serving constraint clarifications (Discussion Topics #758976 & #761511), we experimented with request-level context normalization, producing `submission_v7_frontier_request_context_clean.csv` (Kaggle Ref: **`58675720`**, Public Score: **`0.87472`**).
* **The Mechanism of the Leak**: As confirmed during our analysis (and documented independently by competitors such as Team AM in Topic #762291), the number of candidate items in a request is an extreme label leak:
  * Single-item requests had a **15.2%** watch rate.
  * 2-item requests had an **11.1%** watch rate.
  * 3-item requests had a **7.5%** watch rate.
  * 10+ item requests had a **0.6%** watch rate.
  * Using request size alone yields an AUC of **0.757** without looking at any video or user features.

#### B. Formal Abandonment & Compliance Pivot
* Once the competition hosts confirmed that serving-time inference must be strictly row-independent ($f(t.\text{slice}(i, 1)) == f(t)[i]$) and that request-derived features are prohibited for prize consideration, we **formally abandoned the 0.87 request-grouping approach**.
* We redirected 100% of our efforts into building a strictly serving-time row-independent pipeline that operates on single rows in isolation.

#### C. Formal Submission Designation for Prize Audit
* Because Kaggle automatically evaluates the top 2 public submissions for teams that did not manually select boxes, Kaggle evaluated both:
  1. `58675720` (Score: `0.87472` — pre-clarification request-context benchmark)
  2. `58900015` (Score: `0.83416` — **100% compliant serving-time row-independent champion**)
* **Formal Declaration**: We hereby explicitly designate **`submission_apex_grandmaster_consensus_anchor_70_30.csv` (Ref: `58900015`, Public LB: `0.83416`)** as our sole, official submission for the final prize evaluation. We confirm that `58675720` is ineligible for prizes due to its exploratory request-grouping features.

---

### 8. What Worked vs. What Didn't (Ablation Table)

| Technique | Holdout AUC Impact | Mechanism / Diagnostic Findings |
| :--- | :---: | :--- |
| **Cold-Start `--no-post-id` Specialist** | **+0.0018** | Fixed unseen-post prediction collapse; properly calibrated high watch rates on new posts. |
| **Aligned Geometry `(32,43), (30,46), (31,44)`** | **+0.0012** | Extracted true semantic overlap between user preference heads and post embedding heads. |
| **Hierarchical Bayesian Priors ($m=20$)** | **+0.0015** | Backed off from post $\to$ author $\to$ topic $\to$ global mean; prevented variance on low-exposure IDs. |
| **Multi-Era Convex Ensembling** | **+0.0011** | Combined oblivious trees (CatBoost), leaf-wise trees (LightGBM), and neural nets (DCN-V2). |
| *PyTorch Two-Tower Cosine Models* | *-0.0009* | Inverted unseen post ratios; high memory footprint with minimal rank discrimination. |
| *Day-of-Week Cyclical Features* | *-0.0006* | Caused non-stationary extrapolation drift across the train/test temporal boundary. |
| *Pseudo-Labeling Test Rows* | *+0.0002 (unstable)* | High risk of confirmation bias on noisy positive labels; discarded for final submission. |

---

### 9. Reproduction & Verification Guide

The entire solution is reproducible from the GitHub repository:

#### Step 1: Clone Repository & Install Dependencies
```bash
git clone https://github.com/pranaysb/sharechat-recsys.git
cd sharechat_recsys
pip install -r requirements.txt
```

#### Step 2: Run Automated Single-Row Invariance Verification
Execute our standalone verification test to mathematically confirm serving-time row independence:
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

#### Step 3: Reproduce Final Evaluated Submission
To generate `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Ref: `58900015`):
```bash
python scripts/build_final_submissions.py
```

#### Step 4: Inspect Trained Model Weights
* Direct download: [GitHub Release v1.0.0 (`sharechat_trained_models.zip` - 17 MB)](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0)
* Kaggle Kernel Outputs: [pranaysb/sharechat-recsys-champion-pipeline](https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline)
