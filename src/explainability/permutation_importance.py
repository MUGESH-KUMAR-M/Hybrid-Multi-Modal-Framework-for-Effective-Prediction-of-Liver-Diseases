"""
Fold-safe tabular permutation importance for HepatoFusion models.

Integrated from `notebooks/hepatofusion_main.ipynb` (Section 12):
    Within each test fold, shuffles one tabular marker at a time and measures
    the resulting drop in Quadratic Weighted Kappa (QWK).
"""
from __future__ import annotations

from typing import Callable, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.utils.metrics import qwk_np


def compute_permutation_importance(
    train_fn: Callable[[np.ndarray, int], Tuple[torch.nn.Module, np.ndarray, np.ndarray]],
    predict_fn: Callable[[torch.nn.Module, torch.Tensor, torch.Tensor], Tuple[np.ndarray, np.ndarray, object]],
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    X_vocab: np.ndarray,
    img_feats: np.ndarray,
    y: np.ndarray,
    nafld_cols: Sequence[str],
    num_classes: int,
    seed: int = 42,
    n_perm: int = 5,
) -> pd.Series:
    """Compute mean test-fold QWK drop per tabular feature when permuted."""
    n_feats = len(nafld_cols)
    drops = np.zeros(n_feats, dtype=float)
    cnt = 0
    rng = np.random.default_rng(0)

    for f, (tr, te) in enumerate(splits):
        model, mu, sd = train_fn(tr, seed + f)
        Xte = torch.tensor((X_vocab[te] - mu) / sd, dtype=torch.float32)
        Ite = torch.tensor(img_feats[te], dtype=torch.float32)
        base = qwk_np(y[te], predict_fn(model, Xte, Ite)[1], num_classes)

        for j in range(n_feats):
            ds = []
            for _ in range(n_perm):
                Xp = Xte.clone()
                Xp[:, j] = Xp[rng.permutation(len(te)), j]
                ds.append(base - qwk_np(y[te], predict_fn(model, Xp, Ite)[1], num_classes))
            drops[j] += float(np.nanmean(ds))
        cnt += 1

    return pd.Series(drops / max(1, cnt), index=list(nafld_cols), name="qwk_drop").sort_values(
        ascending=False
    )
