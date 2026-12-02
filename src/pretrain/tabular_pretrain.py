"""
Unlinked tabular pretraining for HepatoFusion (Upgrade A3).

Pretrains the FT-Transformer (`FTEncoder`) on unlinked ILPD (binary) and
Cirrhosis (CORAL-ordinal) datasets using masked-feature reconstruction (25% mask)
plus per-dataset supervised heads. Never touches the 87 linked NAFLD patients.
"""
from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.hepatofusion import CoralHead, FTEncoder, coral_loss


def pretrain_tabular_encoder(
    ext_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    n_vocab: int,
    d_model: int = 64,
    ft_layers: int = 2,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = "cpu",
) -> Optional[Dict[str, torch.Tensor]]:
    """Pretrain FTEncoder on external unlinked tabular datasets and return its state_dict."""
    if not ext_data:
        return None

    torch.manual_seed(seed)
    np.random.seed(seed)

    enc = FTEncoder(n_vocab, d=d_model, layers=ft_layers).to(device)
    recon = nn.Linear(d_model, 1).to(device)
    heads: Dict[str, nn.Module] = {}
    sets = []

    for nm, (X, lab) in ext_data.items():
        mu = np.nan_to_num(np.nanmean(X, 0))
        sd = np.nanstd(X, 0)
        sd = np.where(np.isnan(sd) | (sd < 1e-6), 1.0, sd)
        Kc = int(lab.max()) + 1
        heads[nm] = (nn.Linear(d_model, 1) if Kc == 2 else CoralHead(d_model, Kc)).to(device)
        sets.append(
            (
                nm,
                torch.tensor((X - mu) / sd, dtype=torch.float32, device=device),
                torch.tensor(lab, dtype=torch.long, device=device),
                Kc,
            )
        )

    params = (
        list(enc.parameters())
        + list(recon.parameters())
        + [p for h in heads.values() for p in h.parameters()]
    )
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

    for _ep in range(epochs):
        enc.train()
        for nm, X, lab, Kc in sets:
            perm = torch.randperm(len(X), device=device)
            for i in range(0, len(X), batch_size):
                b = perm[i : i + batch_size]
                xb = X[b]
                obs = ~torch.isnan(xb)
                m = (torch.rand_like(xb) < 0.25) & obs
                xin = xb.clone()
                xin[m] = float("nan")

                h, _ = enc(xin)
                l_rec = (
                    ((recon(h[:, 1:]).squeeze(-1) - torch.nan_to_num(xb, 0.0)) ** 2)[m].mean()
                    if m.any()
                    else torch.tensor(0.0, device=device)
                )
                lg = heads[nm](h[:, 0])
                l_sup = (
                    F.binary_cross_entropy_with_logits(lg.squeeze(-1), lab[b].float())
                    if Kc == 2
                    else coral_loss(lg, lab[b], Kc)
                )
                loss = l_rec + 0.5 * l_sup
                opt.zero_grad()
                loss.backward()
                opt.step()

    return copy.deepcopy(enc.state_dict())
