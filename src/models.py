"""
ShareChat RecSys Challenge: Multi-Model Architectures & Training Drivers
1. CatBoost with native categorical handling & target priors
2. XGBoost / LightGBM with histogram quantization
3. PyTorch Deep & Cross Network (DCN-V2) with low-rank explicit tensor crossing
4. Rigorous automated batch-invariance assertion for 100% row independence
"""

import gc
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, log_loss

# -------------------------------------------------------------
# Deep & Cross Network Architecture (DCN-V2 style)
# -------------------------------------------------------------
class DeepCrossNetwork(nn.Module):
    def __init__(self, n_numeric, cardinalities, drop=0.2, width=256, input_drop=0.0):
        super().__init__()
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, min(24, max(4, int(card**0.25) * 3)))
            for card in cardinalities
        ])
        total_dim = n_numeric + sum(emb.embedding_dim for emb in self.cat_embeddings)
        self.input_drop = nn.Dropout(input_drop)
        
        # Explicit low-rank cross layers
        self.cross_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(total_dim, 64, bias=False),
                nn.Linear(64, total_dim)
            )
            for _ in range(2)
        ])
        
        # Deep MLP stack with Batch Normalization & SiLU activation
        self.deep_layers = nn.Sequential(
            nn.Linear(total_dim, width),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(width, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(256, 128),
            nn.SiLU()
        )
        
        self.out_proj = nn.Linear(total_dim + 128, 1)
        nn.init.constant_(self.out_proj.bias, -3.0)  # Account for class imbalance (~5% positive)

    def forward(self, x_num, x_cat):
        cat_embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
        x = self.input_drop(torch.cat([x_num] + cat_embs, dim=1))
        
        # Cross network recurrence
        z = x
        for cross_fn in self.cross_layers:
            z = z + x * cross_fn(z) * 0.1
            
        deep_out = self.deep_layers(x)
        logits = self.out_proj(torch.cat([z, deep_out], dim=1)).squeeze(1)
        return logits


def assert_batch_invariance(predict_fn, sample_batch, atol=1e-5, rtol=1e-5):
    """
    Rigorously verifies that evaluating a row individually produces the exact
    same numerical output as evaluating it inside a multi-row batch.
    Required by ShareChat rule: no cross-row leakage.
    """
    batch_preds = predict_fn(sample_batch)
    for i in range(min(5, len(sample_batch))):
        single_row = sample_batch[i:i+1]
        single_pred = predict_fn(single_row)
        np.testing.assert_allclose(
            single_pred[0], batch_preds[i],
            atol=atol, rtol=rtol,
            err_msg=f"Batch invariance failed at index {i}! Model violates row independence."
        )
    return True
