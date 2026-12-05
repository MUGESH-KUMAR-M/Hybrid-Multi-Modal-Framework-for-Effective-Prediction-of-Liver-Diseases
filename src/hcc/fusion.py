"""Track E multimodal model: transport clinical Cox + frozen Merlin CT embedding, late fusion (pre-specified 2026-12-05).

  clinical branch  Cox on child_pugh_bc, log10_afp, log2_mask_diameter, multifocal  (the transport inputs)
  CT branch        Merlin 2,048-d embedding -> standardise -> PCA (5 components) -> Cox
  fusion           stacking: an unpenalised Cox on the two branch risks, where the branch risks used to fit it are
                   out-of-fold (5 inner folds) so the stacker never sees in-sample risks
Everything is fitted on WAW-TACE only. The same functions build the frozen bundle and score HCC-TACE-Seg.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.hcc.clinical_model import HORIZONS_DAYS, fit_cox

CLIN = ["child_pugh_bc", "log10_afp", "log2_mask_diameter", "multifocal"]
N_PC = 5
PCS = [f"merlin_pc{i + 1}" for i in range(N_PC)]


# ------------------------------------------------------------------------------------------------ building blocks
def fit_pca(emb: np.ndarray) -> Dict:
    mu, sd = emb.mean(0), emb.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z = (emb - mu) / sd
    _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    comp = vt[:N_PC]
    # sign convention: largest-|loading| coordinate positive (makes the bundle deterministic)
    comp *= np.sign(comp[np.arange(N_PC), np.abs(comp).argmax(1)])[:, None]
    return {"mu": mu, "sd": sd, "zmean": z.mean(0), "components": comp}


def apply_pca(p: Dict, emb: np.ndarray) -> pd.DataFrame:
    z = (emb - p["mu"]) / p["sd"]
    return pd.DataFrame((z - p["zmean"]) @ p["components"].T, columns=PCS)


def fit_branch(x: pd.DataFrame, t, e, pen: float) -> Dict:
    mu, sd = x.mean(), x.std().replace(0, 1.0)
    m = fit_cox((x - mu) / sd, t, e, pen)
    return {"features": list(x.columns), "mu": mu.to_dict(), "sd": sd.to_dict(), "coef": m.params_.to_dict(),
            "penalizer": pen}


def branch_risk(b: Dict, x: pd.DataFrame) -> np.ndarray:
    f = b["features"]
    z = (x[f] - pd.Series(b["mu"])[f]) / pd.Series(b["sd"])[f]
    return z.values @ pd.Series(b["coef"])[f].values


def fit_stacker(r: pd.DataFrame, t, e) -> Dict:
    s = fit_branch(r, t, e, 0.0)
    m = fit_cox((r - pd.Series(s["mu"])) / pd.Series(s["sd"]), t, e, 0.0)
    s0 = m.baseline_survival_
    s["baseline_survival_at_mean"] = {h: float(s0[s0.index <= d].iloc[-1, 0]) for h, d in HORIZONS_DAYS.items()}
    return s


# ------------------------------------------------------------------------------------------------ whole model
def fit_fusion(xc: pd.DataFrame, emb: np.ndarray, t, e, pen_c: float, pen_ct: float, seed: int) -> Dict:
    """xc: clinical transport features (CLIN), emb: Merlin embeddings; rows aligned."""
    t, e = np.asarray(t, float), np.asarray(e, int)
    inner = np.zeros((len(t), 2))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(xc, e):
        p = fit_pca(emb[tr])
        bc = fit_branch(xc.iloc[tr][CLIN].reset_index(drop=True), t[tr], e[tr], pen_c)
        bi = fit_branch(apply_pca(p, emb[tr]), t[tr], e[tr], pen_ct)
        inner[te, 0] = branch_risk(bc, xc.iloc[te].reset_index(drop=True))
        inner[te, 1] = branch_risk(bi, apply_pca(p, emb[te]))
    p = fit_pca(emb)
    bc = fit_branch(xc[CLIN].reset_index(drop=True), t, e, pen_c)
    bi = fit_branch(apply_pca(p, emb), t, e, pen_ct)
    st = fit_stacker(pd.DataFrame(inner, columns=["risk_clinical", "risk_ct"]), t, e)
    return {"pca": p, "clinical": bc, "ct": bi, "stacker": st}


def predict_fusion(model: Dict, xc: pd.DataFrame, emb: np.ndarray):
    r = pd.DataFrame({"risk_clinical": branch_risk(model["clinical"], xc.reset_index(drop=True)),
                      "risk_ct": branch_risk(model["ct"], apply_pca(model["pca"], emb))})
    lp = branch_risk(model["stacker"], r)
    s0 = model["stacker"].get("baseline_survival_at_mean")
    surv = None if s0 is None else np.c_[[s0[h] ** np.exp(lp) for h in HORIZONS_DAYS]].T
    return lp, surv, r


# ------------------------------------------------------------------------------------------------ (de)serialise
def to_json(model: Dict) -> str:
    def conv(o):
        if isinstance(o, np.ndarray):
            return np.round(o, 8).tolist()
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    return json.dumps(conv(model), indent=1)


def from_json(path: Path) -> Dict:
    m = json.loads(Path(path).read_text())
    m["pca"] = {k: np.asarray(v, float) for k, v in m["pca"].items()}
    return m
