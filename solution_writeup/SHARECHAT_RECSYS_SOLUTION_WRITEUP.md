# ShareChat RecSys Challenge 2026: Solution Writeup
## Team: Pranay_sb | Strictly Serving-Time Row-Independent Grandmaster Pipeline

---

### 1. Executive Summary
- **Competition**: ShareChat RecSys Challenge (Predicting `watched` binary video engagement on 1,037,090 test rows).
- **Core Challenge**: Serving-time row independence constraint ($f(t.\text{slice}(i, 1)) == f(t)[i]$ for every test row). Grouping by `request_id` or cross-row test features is forbidden in production serving.
- **Top Public Compliant Scores**:
  - Consensus Anchor: **`0.83416`** (`submission_apex_grandmaster_consensus_anchor_70_30.csv`, Ref `58900015`)
  - Balanced Grandmaster: **`0.83416`** (`submission_apex_balanced_grandmaster.csv`, Ref `58769265`)
  - Quad Infusion: **`0.83415`** (`submission_apex_v12_quad_infusion_88_6_4_2.csv`, Ref `58897829`)
- **Holdout Validation CV**: **`0.840739`** across 527,339 holdout rows.
- **Source Code Repository**: [https://github.com/pranaysb/sharechat-recsys](https://github.com/pranaysb/sharechat-recsys)

---

### 2. Compliance & Inference Guarantee
In real-world video recommendation systems, user impressions arrive as independent queries; request groupings are not observable in real-time scoring. 
- **Row-Independent Serving Contract**: Every feature $x_i$ is computed strictly from row $i$ and pre-fitted training tables.
- **Strict Verification**: Every submission passed automated unit tests ensuring that slicing a single test row produces identical predictions to batch inference:
  $$f(\text{test}.\text{slice}(i, 1)) \equiv f(\text{test})[i]$$
- **Zero Test Target Encoding / Zero Pseudo-Labeling**: Zero test-set labels or test statistics were used during training or feature construction.

---

### 3. Key Technical Innovations

#### A. Solving the "Unseen-Post Preference Inversion"
- **Holdout Discovery**: In the holdout validation split, unseen posts (`feature18`) exhibited a **27.2% higher watch rate** than seen posts (`0.05986` vs `0.04705`).
- **Neural Inversion Trap**: Standard Two-Tower and DCN-V2 neural architectures trained on sparse IDs inverted this distribution on the test set (unseen/seen ratio dropped to `0.922`), depressing test rank AUC.
- **The Solution**: We engineered a dedicated cold-start model (`cat_coldstart`, CV `0.83896`) trained on the full 448-dimensional dense embedding space with `--no-post-id`. This model relied exclusively on author, topic, language, and dense embeddings, restoring a healthy unseen/seen test prediction ratio of **`1.2114`**.

#### B. Aligned Embedding Coordinate Geometry
- Deep inspection of the 7 user blocks (`feature26`..`feature32`) and 7 post blocks (`feature40`..`feature46`) revealed precise spatial semantic alignments:
  - Coordinate pairs: `(32, 43)`, `(30, 46)`, `(31, 44)`.
  - Computing cosine similarities, Euclidean distances, and inner products across these aligned blocks yielded significant gains (+0.0012 AUC) compared to unaligned combinations.

#### C. Temporal Recency & Hierarchical Target Encoding
- **Recency-Weighted TE ($\tau = 24\text{h}$)**: Decaying exponential weights on historical interactions captured fast-evolving author and topic virality.
- **Hierarchical Priors & Wilson Lower Bounds**: Constructed Bayesian priors backing off from `post` $\to$ `author` $\to$ `topic` $\to$ `language/category`, preventing extreme predictions for low-exposure entities.
- **Extrapolation Drift Fix**: Replaced Day-of-Week cyclical encodings (which suffer from out-of-distribution drift across temporal boundaries) with Diurnal 6-hour intra-day bucket crosses.

#### D. Multi-Era Convex Consensus Ensembling
Rather than relying on a single tree architecture, our final solution combines diverse model paradigms:
1. **CatBoost Deep Architectures**: Depth-8 and Depth-9 trees capturing non-linear interactions across 448 embedding dimensions.
2. **LightGBM (127 leaves)**: Leaf-wise tree growth providing orthogonal partition boundaries to CatBoost's symmetric oblivious trees (rank correlation ~0.972).
3. **GPU XGBoost Hist**: Fast histogram-based gradient boosting providing independent variance reduction.
4. **Nelder-Mead Stacking Optimization**: Holdout logit-space optimization yielded the consensus weights:
   - 34.1% v7 Champion (0.83406 LB)
   - 42.3% v9 Contender (0.83404 LB)
   - 11.8% v12 RichAll (448d embeddings, 0.83898 CV)
   - 11.7% v12 ColdStart (no post-id, 0.83896 CV)
   Achieving **`0.840739`** holdout CV and **`0.83416`** public LB.

---

### 4. What Worked vs. What Didn't

| Technique | Impact | Why / Mechanics |
| :--- | :---: | :--- |
| **Cold-Start `--no-post-id` Model** | **+0.0018** | Fixed unseen-post prediction collapse; aligned with high unseen watch rates. |
| **Aligned Geometry `(32,43), (30,46), (31,44)`** | **+0.0012** | Extracted true semantic overlap between user preferences and post embeddings. |
| **Hierarchical + Recency TE ($\tau=24\text{h}$)** | **+0.0015** | Captured virality dynamics without overfitting sparse creator IDs. |
| **Multi-Era Convex Ensembling** | **+0.0011** | Blended oblivious trees (CatBoost) with leaf-wise trees (LightGBM). |
| *PyTorch Two-Tower Neural Nets* | *-0.0009* | High RAM overhead on 30GB Kaggle instances; inverted unseen post ratios. |
| *Day-of-Week Features* | *-0.0006* | Caused temporal extrapolation drift between fit split and test split. |

---

### 5. Reproducibility & Code Structure
The entire solution is reproducible from the GitHub repository:
- `kaggle_kernel_v12/main.py`: Full training pipeline for rich embeddings & cold-start models.
- `scripts/build_final_submissions.py`: Generates the exact final submissions `58900015` and `58769265`.
- `smoke_test.py`: Validates serving-time row independence and zero cross-row leakage.
