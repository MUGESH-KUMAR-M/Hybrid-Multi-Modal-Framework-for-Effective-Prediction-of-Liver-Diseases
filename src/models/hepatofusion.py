"""
HepatoFusion (CMCHT-XAI) Unified Model Family (A0 to A7 + Ablations).

Integrated from `notebooks/hepatofusion_main.ipynb`:
    - Tabular encoders: `FTEncoder` (with NaN src_key_padding_mask),
      `ResMLPTabEncoder`, `MLPTabEncoder`.
    - Heads & losses: `CoralHead`, `coral_loss`, `coral_probs` (A1),
      `focal_loss`, `kl_dirichlet`, `evidential_loss` (A5).
    - Fusion & attention: `CrossAttn`, `sinkhorn_attn` (A6), `CSGGate`.
    - `HepatoFusionModel` (`CMCHT` alias): supports `fusion` ('csg'|'xattn'|'concat'),
      `stage_head` ('ce'|'coral'), `cascade` (CUSP), `cgct` (teacher-forcing),
      `evid` (Dirichlet uncertainty), `sinkhorn`, `n_concepts` (CBM), `p_md`
      (modality dropout with learned `img_fallback`), and `tab_enc`.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FTEncoder(nn.Module):
    """Feature-Tokenizer Transformer. NaN inputs are masked out of attention."""

    def __init__(
        self,
        n_feats: int,
        d: int = 64,
        layers: int = 2,
        heads: int = 4,
        drop: float = 0.1,
    ):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_feats, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(n_feats, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d, heads, 2 * d, drop, batch_first=True, norm_first=True
        )
        self.enc = (
            nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            if layers > 0
            else None
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        miss = torch.isnan(x)
        tok = torch.nan_to_num(x, 0.0).unsqueeze(-1) * self.w + self.b
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], 1)
        pad = torch.cat(
            [torch.zeros(len(x), 1, dtype=torch.bool, device=x.device), miss], 1
        )
        out = tok if self.enc is None else self.enc(tok, src_key_padding_mask=pad)
        return self.norm(out), pad


class ResMLPTabEncoder(nn.Module):
    """Residual MLP over (markers, missing flags) -> n_tok tokens of width d."""

    def __init__(
        self, n_feats: int, d: int = 64, n_tok: int = 4, drop: float = 0.1
    ):
        super().__init__()
        self.n_tok = n_tok
        w = 2 * d
        self.inp = nn.Linear(2 * n_feats, w)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(w),
                    nn.Linear(w, w),
                    nn.GELU(),
                    nn.Dropout(drop),
                    nn.Linear(w, w),
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, n_tok * d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        miss = torch.isnan(x)
        h = self.inp(torch.cat([torch.nan_to_num(x, 0.0), miss.float()], 1))
        for b in self.blocks:
            h = h + b(h)
        pad = torch.zeros(len(x), self.n_tok, dtype=torch.bool, device=x.device)
        return self.norm(self.out(h).view(len(x), self.n_tok, -1)), pad


class MLPTabEncoder(nn.Module):
    """Plain MLP over (markers, missing flags) -> n_tok tokens of width d."""

    def __init__(
        self, n_feats: int, d: int = 64, n_tok: int = 4, drop: float = 0.1
    ):
        super().__init__()
        self.n_tok = n_tok
        self.net = nn.Sequential(
            nn.Linear(2 * n_feats, 2 * d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * d, n_tok * d),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        miss = torch.isnan(x)
        z = torch.cat([torch.nan_to_num(x, 0.0), miss.float()], 1)
        pad = torch.zeros(len(x), self.n_tok, dtype=torch.bool, device=x.device)
        return self.norm(self.net(z).view(len(x), self.n_tok, -1)), pad


class CoralHead(nn.Module):
    """Consistent rank logits: shared weight vector + K-1 ordered biases -> P(y > k)."""

    def __init__(self, d_in: int, K: int):
        super().__init__()
        self.fc = nn.Linear(d_in, 1, bias=False)
        self.b = nn.Parameter(torch.linspace(1.0, -1.0, K - 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(h) + self.b


def coral_loss(logits: torch.Tensor, y: torch.Tensor, K: int) -> torch.Tensor:
    levels = (y.unsqueeze(1) > torch.arange(K - 1, device=y.device)).float()
    return F.binary_cross_entropy_with_logits(logits, levels)


def coral_probs(P: torch.Tensor) -> torch.Tensor:
    P = P.clamp(1e-6, 1 - 1e-6)
    ones = torch.ones(len(P), 1, device=P.device)
    zeros = torch.zeros(len(P), 1, device=P.device)
    pr = (torch.cat([ones, P], 1) - torch.cat([P, zeros], 1)).clamp_min(1e-6)
    return pr / pr.sum(1, keepdim=True)


def focal_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    logp = F.log_softmax(logits, 1)
    lp = logp.gather(1, y[:, None]).squeeze(1)
    pt = lp.exp()
    w = weight[y] if weight is not None else 1.0
    return (-w * (1 - pt) ** gamma * lp).mean()


def kl_dirichlet(alpha: torch.Tensor, K: int) -> torch.Tensor:
    beta = torch.ones(1, K, device=alpha.device)
    S = alpha.sum(1, keepdim=True)
    lnB = torch.lgamma(S) - torch.lgamma(alpha).sum(1, keepdim=True)
    lnB0 = torch.lgamma(beta).sum(1, keepdim=True) - torch.lgamma(beta.sum(1, keepdim=True))
    return (
        ((alpha - beta) * (torch.digamma(alpha) - torch.digamma(S))).sum(1, keepdim=True)
        + lnB
        + lnB0
    ).squeeze(1)


def evidential_loss(
    evidence: torch.Tensor,
    y: torch.Tensor,
    K: int,
    epoch: int,
    anneal: int,
) -> torch.Tensor:
    alpha = evidence + 1
    S = alpha.sum(1, keepdim=True)
    Y = F.one_hot(y, K).float()
    p = alpha / S
    A = ((Y - p) ** 2 + p * (1 - p) / (S + 1)).sum(1)
    kl = kl_dirichlet(Y + (1 - Y) * alpha, K)
    return (A + min(1.0, epoch / max(1, anneal)) * kl).mean()


def sinkhorn_attn(
    logits: torch.Tensor, pad: Optional[torch.Tensor] = None, iters: int = 5
) -> torch.Tensor:
    """Doubly-stochastic Sinkhorn normalization in log space, then row-normalized."""
    for _ in range(iters):
        logits = logits - torch.logsumexp(logits, -1, keepdim=True)
        logits = logits - torch.logsumexp(logits, -2, keepdim=True)
        if pad is not None:
            logits = logits.masked_fill(pad[:, None, None, :], -1e4)
    return (logits - torch.logsumexp(logits, -1, keepdim=True)).exp()


class CrossAttn(nn.Module):
    def __init__(
        self, d: int, heads: int = 4, sinkhorn: bool = False, drop: float = 0.1
    ):
        super().__init__()
        self.h = heads
        self.dk = d // heads
        self.sk = sinkhorn
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(
        self, qt: torch.Tensor, kv: torch.Tensor, pad: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, Tq, _ = qt.shape
        Tk = kv.shape[1]
        q = self.q(qt).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k = self.k(kv).view(B, Tk, self.h, self.dk).transpose(1, 2)
        v = self.v(kv).view(B, Tk, self.h, self.dk).transpose(1, 2)
        lg = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if pad is not None:
            lg = lg.masked_fill(pad[:, None, None, :], -1e4)
        A = sinkhorn_attn(lg, pad) if self.sk else lg.softmax(-1)
        out = (self.drop(A) @ v).transpose(1, 2).reshape(B, Tq, -1)
        return self.norm(qt + self.o(out))


class CSGGate(nn.Module):
    """Counterfactual-sensitivity token gate."""

    def __init__(self, d: int, eps: float = 0.1):
        super().__init__()
        self.probe = nn.Sequential(
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
        )
        self.eps = eps
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(2.0))

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        sens = ((self.probe(tok * (1 + self.eps)) - self.probe(tok)).abs() / self.eps).squeeze(-1)
        sens = sens / (sens.mean(1, keepdim=True) + 1e-6)
        return tok * torch.sigmoid(self.a * sens + self.b).unsqueeze(-1)


class HepatoFusionModel(nn.Module):
    """Configurable HepatoFusion / CMCHT-XAI model covering A0 through A7 + ablations."""

    def __init__(
        self,
        n_feats: int,
        img_dim: int,
        T: int,
        K: int,
        d: int = 64,
        layers: int = 2,
        fusion: str = "csg",
        stage_head: str = "ce",
        cascade: bool = True,
        evid: bool = False,
        sinkhorn: bool = False,
        n_concepts: int = 0,
        p_md: float = 0.0,
        drop: float = 0.1,
        tab_enc: str = "ft",
    ):
        super().__init__()
        self.K = K
        self.fusion = fusion
        self.stage_head = stage_head
        self.cascade = cascade
        self.p_md = p_md
        self.n_concepts = n_concepts

        if tab_enc == "resmlp":
            self.tab: nn.Module = ResMLPTabEncoder(n_feats, d, drop=drop)
        elif tab_enc == "mlp":
            self.tab = MLPTabEncoder(n_feats, d, drop=drop)
        else:
            self.tab = FTEncoder(
                n_feats, d, 0 if tab_enc == "linear" else layers, drop=drop
            )

        self.img_proj = nn.Sequential(nn.LayerNorm(img_dim), nn.Linear(img_dim, d))
        self.img_pos = nn.Parameter(torch.zeros(1, T, d))
        self.img_fallback = nn.Parameter(torch.zeros(1, T, d))

        if fusion in ("csg", "xattn"):
            self.ca_i = CrossAttn(d, sinkhorn=sinkhorn, drop=drop)
            self.ca_t = CrossAttn(d, sinkhorn=sinkhorn, drop=drop)
        if fusion == "csg":
            self.g_i = CSGGate(d)
            self.g_t = CSGGate(d)

        self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop))
        base = d
        if n_concepts:
            self.concept = nn.Linear(d, n_concepts)
            base = n_concepts

        self.sev = nn.Linear(base, 1)
        hin = base + (1 if cascade else 0)
        self.head = nn.Linear(hin, K) if stage_head == "ce" else CoralHead(hin, K)
        self.evid_head = nn.Linear(hin, K) if evid else None

    def forward(
        self,
        x_tab: torch.Tensor,
        x_img: torch.Tensor,
        y_sev: Optional[torch.Tensor] = None,
        tf_prob: float = 0.0,
        img_present: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = len(x_tab)
        if self.training and self.p_md > 0:
            r = torch.rand(B, device=x_tab.device)
            drop_img = r < self.p_md
            drop_tab = (r >= self.p_md) & (r < 2 * self.p_md)
            x_tab = torch.where(
                drop_tab[:, None], torch.full_like(x_tab, float("nan")), x_tab
            )
            keep = ~drop_img
            img_present = keep if img_present is None else (img_present & keep)

        tab, pad = self.tab(x_tab)
        img = self.img_proj(x_img) + self.img_pos
        if img_present is not None:
            img = torch.where(
                img_present[:, None, None], img, self.img_fallback.expand(B, -1, -1)
            )

        if self.fusion == "concat":
            keep_t = (~pad).float().unsqueeze(-1)
            ht = (tab * keep_t).sum(1) / keep_t.sum(1).clamp_min(1.0)
            hi = img.mean(1)
        else:
            tg, ig = (self.g_t(tab), self.g_i(img)) if self.fusion == "csg" else (tab, img)
            hi = self.ca_i(img, tg, pad).mean(1)
            ht = self.ca_t(tab, ig)[:, 0]

        h = self.mix(torch.cat([ht, hi], 1))
        out: Dict[str, torch.Tensor] = {}
        if self.n_concepts:
            out["concepts"] = self.concept(h)
            h = (torch.sigmoid(out["concepts"]) - 0.5) * 6.0

        sev = torch.sigmoid(self.sev(h)).squeeze(-1)
        out["sev"] = sev

        if self.cascade:
            if self.training and y_sev is not None and tf_prob > 0:
                use_true = (torch.rand(B, device=x_tab.device) < tf_prob).float()
                cond = use_true * y_sev + (1 - use_true) * sev.detach()
            else:
                cond = sev.detach()
            h = torch.cat([h, cond.unsqueeze(-1)], 1)

        out["logits"] = self.head(h)
        if self.evid_head is not None:
            out["evidence"] = F.softplus(self.evid_head(h))
        return out


CMCHT = HepatoFusionModel


def decode_predictions(
    model: HepatoFusionModel, out: Dict[str, torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    if model.stage_head == "ce":
        p = out["logits"].softmax(1)
        return p, p.argmax(1)
    P = out["logits"].sigmoid()
    return coral_probs(P), (P > 0.5).sum(1)


def get_variant_configs(upgraded_img_key: str = "dinov2") -> OrderedDict[str, Dict]:
    """Return the canonical A0->A7 upgrade ladder + A0-1/2/3 ablations."""
    base = dict(
        img="imagenet_swin",
        fusion="csg",
        stage_head="ce",
        cascade=True,
        cgct=True,
        evid=False,
        sinkhorn=False,
        cbm=False,
        tab_pre=False,
        p_md=0.0,
    )
    upd = lambda prev, **kw: {**prev, **kw}
    a0 = dict(base)
    a1 = upd(a0, stage_head="coral")
    a2 = upd(a1, p_md=0.25)
    a3 = upd(a2, tab_pre=True)
    a4 = upd(a3, img=upgraded_img_key)
    a5 = upd(a4, evid=True)
    a6 = upd(a5, sinkhorn=True)
    a7 = upd(a6, cbm=True)
    return OrderedDict(
        [
            ("A0 Original (CSG+CUSP+CGCT, focal)", a0),
            ("A0-1 no CSG gate (plain x-attn)", upd(a0, fusion="xattn")),
            ("A0-2 no cascade (no CUSP, no CGCT)", upd(a0, cascade=False, cgct=False)),
            ("A0-3 no CGCT (cascade, no sched.)", upd(a0, cgct=False)),
            ("A1 +CORAL ordinal staging", a1),
            ("A2 +modality dropout", a2),
            ("A3 +tabular pretraining", a3),
            ("A4 +better image features", a4),
            ("A5 +evidential head", a5),
            ("A6 +Sinkhorn OT attention", a6),
            ("A7 +concept bottleneck", a7),
        ]
    )
