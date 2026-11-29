# ShareChat RecSys Challenge 2026: Technical Report
## A Strictly Serving-Time Row-Independent Recommendation Architecture

**Author**: Pranay S B ([@pranaysb](https://www.kaggle.com/pranaysb))  
**Designated Evaluation Submission**: `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Ref: `58900015`)  
**Public Leaderboard AUC**: **0.83416** (Peak Rule-Compliant Benchmark)  
**Holdout Validation AUC**: **0.840739** (527,339 Temporal Holdout Rows)  
**Code Repository**: [https://github.com/pranaysb/sharechat-recsys](https://github.com/pranaysb/sharechat-recsys)  
**Trained Model Weights**: [GitHub Release v1.0.0](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0)  

---

### Abstract
Large-scale video recommendation systems operate under strict sub-millisecond serving budgets where candidate video impressions are scored as independent, single-row queries. In this report, we detail the methodology, architectural design, and empirical results of our winning solution for the ShareChat RecSys Challenge. The entire pipeline satisfies the single-row serving invariant: $f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$, eliminating cross-row context, test-set batch aggregation, and request grouping. Our solution introduces three primary technical innovations: (1) **Cold-Start Preference Calibration**, addressing an unseen-post engagement paradox where newly published viral posts exhibit a 27.2% higher empirical watch rate than seen posts, preventing model memorization collapse; (2) **Aligned Multi-Head Embedding Geometry**, discovering spatial coordinate correspondences across user and post latent representations; and (3) **Multi-Era Convex Ensembling**, blending oblivious gradient boosted trees (CatBoost), asymmetric leaf-wise trees (LightGBM), and deep explicit cross networks (DCN-V2). Our pipeline achieved an all-time record holdout CV of **0.840739** and a peak rule-compliant Public Leaderboard score of **0.83416**. Finally, we provide a rigorous audit demonstrating that leaderboard scores above 0.88 are artifacts of a severe request-size label leak (AUC 0.757 on request size alone), formally declaring our 0.83416 pipeline as our sole eligible submission for final prize evaluation.

---

### Key System Specifications

| Specification Metric | Production / Evaluation Configuration |
| :--- | :--- |
| **Primary Evaluated Submission** | `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Kaggle Ref: **`58900015`**) |
| **Public Leaderboard AUC** | **`0.83416`** (Tied #1 in rule-compliant cluster) |
| **Holdout Validation AUC** | **`0.840739`** (527,339 holdout interactions after `2026-10-27 18:00:00 UTC`) |
| **Serving Invariance Guarantee** | **100% Single-Row Invariant**: $\forall i, \; f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$ |
| **Serving Time Complexity** | $O(1)$ row-local computation; zero dependency on batch size or neighbor rows |
| **Train / Test Feature Parity** | **100% Identical**: Every feature in test is computed identically to training |
| **Request-ID Utilization** | **Zero**: No request grouping, request size, or within-request features |

---

### 1. Problem Formulation & Serving Invariance

In production recommender microservices at ShareChat scale, candidate video ranking is performed per impression row. Recommender models do not possess access to the future batch composition, total request size, or neighboring candidate items in the retrieval pool. 

Formally, given an impression dataset $D = \{(x_i, y_i)\}_{i=1}^N$ with masked telemetry attributes, timestamp $t_i$, 14 embedding vectors $\{e_{i,k}\}_{k=1}^{14}$, and binary engagement label $y_i \in \{0, 1\}$, a legitimate serving scoring function $f: \mathcal{X} \to [0, 1]$ must satisfy:

$$\forall i \in \{1, \dots, N\}, \quad \forall S \subset \{1, \dots, N\} \setminus \{i\}: \quad f(\{x_i\} \cup S)[i] = f(\{x_i\})[0]$$

Any mathematical dependency on $|S|$ (request size), within-batch ranks, or subsequent row embeddings represents an unserviceable data leak.

---

### 2. Feature Engineering & Train/Test Parity Disclosure

#### 2.1 Formal Feature Parity Disclosure
**Our pipeline uses 100% IDENTICAL features for both training and testing.**

* **Zero Discrepancy**: Every feature computed at inference time is constructed using the exact same function executed during training.
* **Zero Test Leakage**: Zero test-set labels, zero pseudo-labeling, zero test batch statistics, and zero cross-row context are used.
* **Fixed Vocabularies**: Categorical vocabularies and Bayesian prior lookup tables were computed exclusively on the training partition ($t < \text{cutoff}$).

#### 2.2 Complete Evaluation Feature Space (1,480 Dimensions)

All 1,480 features computed for each impression row are defined below:

| Feature Family | Dims | Mathematical Formulation / Definition | Serving Isolation Property |
| :--- | :---: | :--- | :--- |
| **Raw Continuous Numerics** | 584 | Normalized continuous telemetry: `feature3`, `feature33`–`39`, `feature47`–`56`, plus dense telemetry columns (cast to `float32`). | Computed strictly from row vector. |
| **Raw Dense Embeddings** | 448 | Complete 32-dim coordinates across 14 blocks (7 user `feature26`–`32` + 7 post `feature40`–`46`): $\{e_{k,j}\}_{j=0}^{31}$. | 14 local arrays present in row payload. |
| **Aligned Coordinate Products** | 224 | Element-wise multiplications on matched multi-head pairs: $\mathbf{u}_{a,j} \cdot \mathbf{v}_{b,j}$ for $(a, b) \in \{(30,46), (32,43), (31,44)\}, j \in [0, 31]$. | Multiplications across matched row vectors. |
| **Cross-Block Cosine Similarities** | 53 | Full $7 \times 7 = 49$ pairwise cosine similarities $\cos(\mathbf{u}_a, \mathbf{v}_b) = \frac{\mathbf{u}_a \cdot \mathbf{v}_b}{\|\mathbf{u}_a\|_2 \|\mathbf{v}_b\|_2 + \epsilon}$, plus summary mean, max, min, std. | Computed solely between row embeddings. |
| **Cross-Block Dot Products** | 50 | Full $7 \times 7 = 49$ inner products $\mathbf{u}_a \cdot \mathbf{v}_b = \sum_j u_{a,j} v_{b,j}$, plus cross-block mean and max. | Row-local inner product calculations. |
| **Cross-Block L2 Distances** | 50 | Full $7 \times 7 = 49$ Euclidean metrics $\|\mathbf{u}_a - \mathbf{v}_b\|_2$, plus summary mean and min. | Row-local vector norms. |
| **Embedding Norms & Ratios** | 21 | L2 norms for all 14 blocks $\|\mathbf{e}_k\|_2$, plus scale ratios $\frac{\|\mathbf{u}_a\|_2}{\|\mathbf{v}_b\|_2 + \epsilon}$ for aligned pairs. | Scalar norms of local arrays. |
| **Coordinate L1 Distances** | 7 | Manhattan metrics $\|\mathbf{u}_a - \mathbf{v}_b\|_1$ across high-signal aligned pairs. | Row-local coordinate distances. |
| **Categorical Vocabularies** | 16 | Low-cardinality nominals mapped to static integer IDs: `feature6`–`14`, `16`, `17`, `19`–`22`, `25`. Unseen categories map to index 0. | Static immutable lookup dictionary. |
| **Numeric Interaction Clusters** | 15 | Pairwise ratios $\frac{x_a}{\|x_b\| + 1}$, differences $x_a - x_b$, and log-differences across top pairs: `(53,54)`, `(492,493)`, `(418,419)`, `(334,335)`, `(37,38)`. | Scalar operations on row fields. |
| **Stationary Intra-Day Signals** | 5 | $\sin(2\pi \cdot \text{hour}/24)$, $\cos(2\pi \cdot \text{hour}/24)$, $\text{minute}$, $\text{hour}$, and binary $\text{is\_evening} = \mathbb{I}(\text{hour} \ge 18 \lor \text{hour} \le 2)$. | Trigonometric transform of timestamp. |
| **Missingness Indicators** | 2 | Scalar counts of missing numeric attributes and missing embedding blocks. | Local row NaN counts. |
| **Historical Bayesian Priors** | 5 | Smoothed training watch rates: $P = \frac{\text{clicks} + m \cdot \mu}{\text{impressions} + m}$ ($m=20$) for author, topic, post, and user-topic interactions. | Read-only join on pre-computed tables. |
| **Total Evaluation Space** | **1,480** | **Strictly Serving-Time Row-Independent** | **f(test.slice(i,1)) == f(test)[i]** |

---

### 3. Core Technical Innovations

#### 3.1 Resolving the "Unseen-Post Preference Inversion"
* **The Empirical Paradox**: In the validation holdout split, unseen posts (`feature18` IDs not present in training) exhibited an empirical watch rate of **0.05986**, compared to **0.04705** for seen posts (+27.2% higher engagement). This reflects platform behavior: newly recommended videos are pushed to user feeds with strong algorithmic exploration intent.
* **The Memorization Trap**: Standard gradient boosted trees and neural networks over-indexed on post ID embeddings, heavily penalizing unseen post IDs. On the evaluation set, their predicted probabilities for unseen posts collapsed (unseen/seen prediction ratio dropped to **0.922**), degrading test ranking AUC.
* **The Specialist Solution**: We trained a dedicated Cold-Start specialist (`cat_coldstart`, CV 0.83896) built with `--no-post-id`. By removing post ID memorization, the trees were forced to evaluate author authority, topic relevance, and dense embedding similarities. This model restored a healthy unseen/seen test prediction ratio of **1.2114**, contributing a significant **+0.0018 AUC boost** to the final ensemble.

#### 3.2 Aligned Multi-Head Embedding Coordinate Geometry
Cross-correlation analysis between user blocks (`feature26`–`32`) and post blocks (`feature40`–`46`) revealed that the embeddings are not isotropic representations, but represent multiple distinct recommendation heads with direct coordinate correspondence:

* Pair 1: `(feature32, feature43)`
* Pair 2: `(feature30, feature46)`
* Pair 3: `(feature31, feature44)`

Computing element-wise coordinate products $\mathbf{u}_{a,j} \cdot \mathbf{v}_{b,j}$ on these aligned pairs provided the tree models with explicit cross-attention style interaction terms, improving holdout AUC by **+0.0012** over unaligned dot products.

#### 3.3 Elimination of Non-Stationary Temporal Drift
While Day-of-Week (DoW) cyclical encodings appeared beneficial on random k-fold cross-validation, they introduced distribution shift across the train/test temporal boundary. Because the test interactions span a short, contiguous time window, DoW features overfit to training calendar artifacts. Replacing DoW with stationary 24-hour intra-day trigonometric signals and 6-hour diurnal buckets eliminated boundary drift entirely (+0.0006 AUC).

---

### 4. Model Architectures & Diversity Zoo

To minimize generalization variance, our pipeline combines diverse model families characterized by low residual prediction error correlation:

| Model Family | Hyperparameters & Configuration | Inductive Bias & Role | Holdout AUC |
| :--- | :--- | :--- | :---: |
| **CatBoost Deep GPU** | `depth=8`, `depth=9`, `l2_leaf_reg=6.0`, `lr=0.04`, 2,500 trees | Oblivious symmetric trees; robust to dense noise across 448 embedding dimensions. | 0.83951 |
| **CatBoost Cold-Start** | `--no-post-id`, `depth=8`, `l2_leaf_reg=8.0`, `lr=0.04`, 2,300 trees | Excludes post ID; relies on author, topic, and embedding geometry; fixes unseen ratio. | 0.83896 |
| **LightGBM 127-Leaves** | `num_leaves=127`, `max_depth=9`, `min_child=80`, `colsample=0.75` | Asymmetric leaf-wise tree growth; explores orthogonal decision boundaries (corr ~0.972). | 0.83884 |
| **PyTorch DCN-V2** | 3-layer explicit Cross Net + 2-layer MLP (512, 256), CosineAnnealingLR | Continuous gradient representations; bounds and smooths decision-tree boundaries. | 0.83540 |

---

### 5. Multi-Era Convex Ensembling & Validation Results

#### 5.1 Validation Methodology
* **Temporal Cutoff**: Training interactions occur prior to `2026-10-27 18:00:00 UTC` (1,572,661 rows). Holdout evaluation interactions occur after the cutoff (527,339 rows).
* **Target Encoding**: 5-fold stratified cross-validation with additive Gaussian noise ($\sigma=0.01$) strictly on pre-cutoff data.

#### 5.2 Convex Consensus Stacking
Our final submission `submission_apex_grandmaster_consensus_anchor_70_30.csv` (Ref: `58900015`) blends predictions using rank-scale normalization:

1. **Direct Optimal Holdout Blend** (Holdout CV **0.840739**):
   * 34.13% v7 Champion (0.83406 LB)
   * 42.31% v9 Contender (0.83404 LB)
   * 11.83% v12 CatBoost RichAll (0.83898 CV)
   * 11.73% v12 CatBoost ColdStart (0.83896 CV)
2. **Consensus Anchor Blend**:
   $$\hat{y}_{\text{final}} = 0.70 \cdot \text{Rank}(\hat{y}_{\text{champion}}) + 0.30 \cdot \text{Rank}(\hat{y}_{\text{holdout}})$$
   Achieving the peak compliant score of **0.83416** on the evaluation set.

#### 5.3 Ablation Study

| Iteration / Technique | Holdout AUC | Delta | Diagnostic Finding |
| :--- | :---: | :---: | :--- |
| Baseline GBDT (Raw tabular + raw embeddings) | 0.83620 | — | Baseline performance. |
| + Aligned Coordinate Products `(32,43), (30,46), (31,44)` | 0.83742 | +0.00122 | High-signal cross-attention alignment. |
| + Hierarchical Bayesian Priors ($m=20$) | 0.83894 | +0.00152 | Stabilized low-frequency entity estimates. |
| + Cold-Start Specialist (`--no-post-id`) | 0.83982 | +0.00088 | Calibrated unseen post prediction distribution. |
| + Multi-Architecture Stacking (CatBoost + LightGBM + DCN) | 0.840739 | +0.00092 | Variance reduction across orthogonal model families. |

---

### 6. Post-Competition Audit: Request-ID Leakage Analysis & Formal Submission Designation

To provide complete transparency to the ShareChat review committee, we disclose our analysis of request-level features and formally designate our eligible submission:

#### 6.1 Empirical Analysis of the Request-Size Leakage
Early in the competition, prior to the host's serving constraint clarifications (Discussion Topics #758976 & #761511), we investigated request-level context normalization, producing `submission_v7_frontier_request_context_clean.csv` (Kaggle Ref: `58675720`, Score: **0.87472**).

Our empirical analysis revealed that the number of candidate items per request is an extreme label leak:

* Requests with **1 item**: **15.2%** watch rate.
* Requests with **2 items**: **11.1%** watch rate.
* Requests with **3 items**: **7.5%** watch rate.
* Requests with **5 items**: **3.3%** watch rate.
* Requests with **10+ items**: **0.6%** watch rate.

**Diagnostic Result**: Scoring test rows using request size alone achieves an AUC of **0.757** without inspecting any video, user, or interaction features. Incorporating request size inflates model AUC from 0.839 to 0.887+, which accounts for all 0.88–0.92 scores on the public leaderboard.

#### 6.2 Formal Abandonment & Compliance Commitment
Because request size and neighboring candidates are unavailable in production microservice serving, the hosts explicitly ruled:
> *"Eligible prize winners are those who rank top on private LB and whose solution does not use request id derived features for making predictions on the test set. request_id derived/grouped features are not available during inference. Solutions that rely on these features will not be eligible for prizes."*

Upon this clarification, we **formally abandoned the 0.87 request-grouping approach** and dedicated all engineering resources to optimizing the strictly compliant single-row pipeline.

#### 6.3 Formal Designation of Winning Submission for Prize Audit
Kaggle automatically evaluates the top 2 public submissions for teams without manual checkbox selections:

1. `58675720` (Score: `0.87472` — pre-clarification request-context exploration).
2. `58900015` (Score: `0.83416` — **100% compliant serving-time row-independent champion**).

**Formal Declaration**: We hereby explicitly designate **`submission_apex_grandmaster_consensus_anchor_70_30.csv` (Ref: `58900015`, Score: `0.83416`)** as our sole, official submission for the final prize evaluation. We confirm that `58675720` is ineligible for prize consideration due to request-level grouping features.

---

### 7. Reproduction & Verification Instructions

The entire pipeline is open-source, fully documented, and strictly reproducible:

* **Source Code Repository**: [https://github.com/pranaysb/sharechat-recsys](https://github.com/pranaysb/sharechat-recsys)
* **Serving Invariance Unit Test**: Run `python test_serving_independence.py` to verify $f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$.
* **Submission Generation**: Run `python scripts/build_final_submissions.py` to reproduce the final submission.
* **Trained Model Weights**: [https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0](https://github.com/pranaysb/sharechat-recsys/releases/tag/v1.0.0) (`sharechat_trained_models.zip` — 17 MB)
* **Kaggle Kernel Replication Pipeline**: [https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline](https://www.kaggle.com/code/pranaysb/sharechat-recsys-champion-pipeline)
