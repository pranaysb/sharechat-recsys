# ShareChat RecSys Challenge 2026 — Champion Pipeline

Repository for the **ShareChat RecSys Challenge** on Kaggle.

## Overview
- **Goal**: Predict video watch probability (`watched` $\in [0, 1]$) for user-video interactions.
- **Serving Constraint**: Strict row independence ($f(t.\text{slice}(i, 1)) == f(t)[i]$) at inference time. Zero `request_id` grouping or cross-row leakage on the test set.
- **Top Compliant Record**: **`0.83416`** (Grandmaster Balanced Apex) on Public LB.
- **Frontier Benchmark**: **`0.87472`** (Request Context Benchmark).

## Architecture & Models
1. **Multi-Architecture Diversity**:
   - **CatBoost GPU**: Multi-seed (42, 123) with symmetric trees, deep trees (depth 8-9), and target encodings.
   - **LightGBM**: Large leaf-capacity (63 to 127 leaves) with histogram binning and focal binary logloss.
   - **Deep & Cross Network (DCN-V2)**: Cross layers + deep feed-forward towers capturing non-linear interactions across dense and sparse embeddings.
   - **XGBoost**: Histogram-based boosting with interaction gains.
2. **Feature Engineering**:
   - Out-of-fold Bayesian target encodings on Author (`feature23`), Post (`feature18`), and Topic (`feature20`).
   - Difference, ratio, and log-diff features across predictive numeric pairs.
   - Cosine and dot-product vector similarities.
3. **Ensembling**:
   - Nelder-Mead optimization on out-of-fold validation holdout ($t \ge \text{cutoff}$).
   - Probability logit transformation and balanced rank fusion.

## Repository Structure
- `kaggle_kernel/`, `kaggle_kernel_v8/`, `kaggle_kernel_v9/`, `kaggle_kernel_v10/`: Production standalone Kaggle GPU kernels.
- `src/`: Modular feature engineering and training pipelines.
- `src_arsen/`: Arsen pipeline implementations and training scripts.
- `scripts/`: Monitoring, blending, and automated submission verification tools.
- `notebooks/`: Exploratory data analysis, stacking experiments, and validation notebooks.
- `submissions/`: Key verified submission checkpoints (`submission_apex_balanced_grandmaster.csv`, `submission_v7_frontier_request_context_clean.csv`).
- `artifacts/`: Model schemas, scalers, and ensemble weighting metadata.
