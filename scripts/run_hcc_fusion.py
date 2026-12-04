"""Track E, hypotheses E1 + E3 (internal): paired CT + clinical fusion for survival after first TACE (WAW-TACE).

Both modalities come from the same 233 patients (pairing verified 2026-12-04, see data/README.md).

Pre-specified on 2026-12-04, before running (follows run_hcc_ct_addon.py, which used CT shape/volume only):
  Clinical branch : compact Cox (ALBI, log10 AFP, log2 largest diameter, multifocal) = primary model.
  CT branch       : 4 shape/volume features (run_hcc_ct_addon.ct_features)
                    + tumour intensity/texture radiomics of the largest tumour (first-order, GLCM, GLDM, GLRLM, GLSZM,
                    NGTDM; 93 features) from the ARTERIAL phase (phase 1: the phase with the hand-drawn tumour masks,
                    mean tumour HU 69 vs 39 native / 82 portal / 69 delayed); portal phase (2) if arterial is missing.
                    Inside each training fold: median imputation -> Yeo-Johnson + standardisation -> PCA, 5 components.
  Fusion variants :
    early fusion  : one penalised Cox on compact + CT block
    late fusion   : stacking. Each branch's risk is computed out-of-fold inside the training fold (5 inner folds),
                    an unpenalised Cox is fitted on [clinical risk, CT risk], then applied to the branch risks of the
                    test fold (branches refitted on the whole training fold).
  Context         : CT-only Cox, mHAP-II.
Validation: identical 10 x 5-fold CV as run_hcc_clinical_model.py; penalties chosen in inner CV (partial likelihood).
E1 (CT adds to clinical) supported if the paired-bootstrap 95 % CI of dC (best fusion - compact) has lower bound > 0.
E3 (fusion design matters) supported if dC (late - early) CI excludes 0.
Limits: the radiomics are the ones supplied with WAW-TACE. For the external test the same extraction (pyradiomics,
same settings) must be rerun on HCC-TACE-Seg; until then texture results are internal only.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from src.hcc.clinical_model import FEATURE_SETS, design, raw_from_waw  # noqa: E402
from run_hcc_clinical_model import (N_REP, SEED, boot_ci, boot_delta, calibration, choose_penalty,  # noqa: E402
                                    cox_predict, metrics)
from run_hcc_ct_addon import CT_FEATURES, ct_features  # noqa: E402

warnings.filterwarnings("ignore")
RAW = REPO / "data/raw/waw_tace/clinical_data_wawtace_v2_15_07_2024.xlsx"
RAD = REPO / "data/raw/waw_tace/radiomics_data_wawtace_09_05_2024.xlsx"
OUT = REPO / "results/hcc_tace"
T = "largest_liver_tumor_"
N_PC = 5
ARTERIAL, PORTAL = 1, 2
COMPACT = FEATURE_SETS["compact"]
PCS = [f"ct_texture_pc{i + 1}" for i in range(N_PC)]


def texture_table(rad: pd.DataFrame) -> pd.DataFrame:
    """Arterial-phase tumour intensity/texture radiomics per patient (portal phase as fallback)."""
    cols = [c for c in rad.columns if c.startswith(T) and not c.startswith(T + "shape_")]
    ok = rad[T + "shape_MeshVolume"].fillna(0) > 0
    art = rad[ok & (rad.phase == ARTERIAL)].groupby("PATPRI")[cols].first()
    por = rad[ok & (rad.phase == PORTAL)].groupby("PATPRI")[cols].first()
    return art.combine_first(por)


def texture_pcs(tr: pd.DataFrame, te: pd.DataFrame):
    """Fold-safe texture compression: everything is fitted on the training rows only."""
    keep = tr.columns[tr.std() > 1e-9]
    med = tr[keep].median()
    pt = PowerTransformer(method="yeo-johnson", standardize=True).fit(tr[keep].fillna(med))
    pca = PCA(N_PC, random_state=SEED).fit(pt.transform(tr[keep].fillna(med)))
    f = lambda d: pd.DataFrame(pca.transform(pt.transform(d[keep].fillna(med))), columns=PCS, index=d.index)
    return f(tr), f(te), pca.explained_variance_ratio_


def blocks(x, tex, tr, te):
    """Model matrices for one split: clinical + shape (median-imputed) and texture PCs, fitted on tr."""
    base = x[COMPACT + CT_FEATURES]
    med = base.iloc[tr].median()
    btr, bte = base.iloc[tr].fillna(med), base.iloc[te].fillna(med)
    ptr, pte, evr = texture_pcs(tex.iloc[tr], tex.iloc[te])
    return pd.concat([btr, ptr], axis=1), pd.concat([bte, pte], axis=1), evr


CT_BLOCK = CT_FEATURES + PCS
MODELS = {"compact Cox": COMPACT, "CT-only Cox": CT_BLOCK, "early fusion": COMPACT + CT_BLOCK,
          "late fusion": None, "mHAP-II": None}


def late_fusion(x, tex, t, e, tr, te, pen_c, pen_ct, seed):
    """Stacking with inner out-of-fold branch risks (no test information, no in-sample risks)."""
    inner = np.zeros((len(tr), 2))
    for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, e[tr]):
        a, b, _ = blocks(x, tex, tr[itr], tr[ite])
        inner[ite, 0] = cox_predict(a[COMPACT], t[tr][itr], e[tr][itr], b[COMPACT], pen_c)[0]
        inner[ite, 1] = cox_predict(a[CT_BLOCK], t[tr][itr], e[tr][itr], b[CT_BLOCK], pen_ct)[0]
    a, b, _ = blocks(x, tex, tr, te)
    outer = np.c_[cox_predict(a[COMPACT], t[tr], e[tr], b[COMPACT], pen_c)[0],
                  cox_predict(a[CT_BLOCK], t[tr], e[tr], b[CT_BLOCK], pen_ct)[0]]
    cols = ["risk_clinical", "risk_ct"]
    sr, ss = cox_predict(pd.DataFrame(inner, columns=cols), t[tr], e[tr], pd.DataFrame(outer, columns=cols), 0.0)
    return sr, ss


def main():
    d = pd.read_excel(RAW)
    rad = pd.read_excel(RAD)
    ids = d.PATPRI.values
    x = pd.concat([design(raw_from_waw(d)), ct_features(rad).reindex(ids).reset_index(drop=True)], axis=1)
    tex = texture_table(rad).reindex(ids).reset_index(drop=True)
    art_ids = set(rad[(rad.phase == ARTERIAL) & (rad[T + "shape_MeshVolume"].fillna(0) > 0)].PATPRI)
    tex_src = {"arterial": int(sum(i in art_ids for i in ids)),
               "portal_fallback": int(tex.notna().any(axis=1).sum() - sum(i in art_ids for i in ids)),
               "missing": int((~tex.notna().any(axis=1)).sum())}
    t, e, n = d.survival_time.to_numpy(float), d.death.to_numpy(int), len(d)

    per_rep = {m: [] for m in MODELS}; oof_r = {m: np.zeros(n) for m in MODELS}
    oof_s = {m: np.zeros((n, 3)) for m in MODELS}; pens = {m: [] for m in MODELS}; evrs = []
    for r in range(N_REP):
        rr = {m: np.zeros(n) for m in MODELS}; rs = {m: np.zeros((n, 3)) for m in MODELS}
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(x, e)):
            xtr, xte, evr = blocks(x, tex, tr, te); evrs.append(evr)
            seed = SEED + 100 * r + k
            for m, fs in MODELS.items():
                if fs is None:
                    continue
                pen = choose_penalty(xtr[fs].reset_index(drop=True), t[tr], e[tr], seed)
                pens[m].append(pen)
                rr[m][te], rs[m][te] = cox_predict(xtr[fs], t[tr], e[tr], xte[fs], pen)
            sx = d[["mhap_2"]].rename(columns={"mhap_2": "score"})
            sx = sx.fillna(sx.iloc[tr].median())          # mHAP-II has a few missing values (as in run_hcc_ct_addon)
            rr["mHAP-II"][te], rs["mHAP-II"][te] = cox_predict(sx.iloc[tr], t[tr], e[tr], sx.iloc[te], 0.0)
            rr["late fusion"][te], rs["late fusion"][te] = late_fusion(
                x, tex, t, e, tr, te, pens["compact Cox"][-1], pens["CT-only Cox"][-1], seed)
        for m in MODELS:
            per_rep[m].append(metrics(t, e, rr[m], rs[m]))
            oof_r[m] += rr[m] / N_REP; oof_s[m] += rs[m] / N_REP
        print(f"repeat {r + 1}/{N_REP}", flush=True)

    rng = np.random.default_rng(SEED)
    summ = {}
    for m in MODELS:
        df = pd.DataFrame(per_rep[m]).drop(columns="ibs_3y")
        summ[m] = {k: round(float(df[k].mean()), 3) for k in df.columns}
        summ[m]["harrell_c_ci95"] = [round(v, 3) for v in boot_ci(t, e, oof_r[m], rng)]
        summ[m]["calibration_slope"] = {h: round(v["calibration_slope"], 2)
                                        for h, v in calibration(t, e, oof_s[m]).items()}
        if pens[m]:
            summ[m]["penalty_median"] = float(np.median(pens[m]))
    pairs = [("early fusion", "compact Cox"), ("late fusion", "compact Cox"), ("late fusion", "early fusion"),
             ("early fusion", "mHAP-II"), ("late fusion", "mHAP-II"), ("CT-only Cox", "mHAP-II")]
    delta = {f"{a} vs {b}": [round(v, 3) for v in boot_delta(t, e, oof_r[a], oof_r[b], rng)] for a, b in pairs}
    rep = {f"{a} - compact Cox": [round(x1["harrell_c"] - x2["harrell_c"], 4)
                                  for x1, x2 in zip(per_rep[a], per_rep["compact Cox"])]
           for a in ("early fusion", "late fusion")}
    single = (d.lesions_number == 1).to_numpy()
    sub = {m: round(concordance_index(t[single], -oof_r[m][single], e[single]), 3) for m in MODELS}
    best = max(("early fusion", "late fusion"), key=lambda m: summ[m]["harrell_c"])
    e1 = delta[f"{best} vs compact Cox"][0] > 0
    lf = delta["late fusion vs early fusion"]
    e3 = lf[0] > 0 or lf[1] < 0
    evr = np.mean(evrs, axis=0)
    res = {"n": n, "events": int(e.sum()), "texture_source": tex_src, "n_texture_features": int(tex.shape[1]),
           "pca_explained_variance": [round(float(v), 3) for v in evr], "models": summ, "delta_c_ci95": delta,
           "delta_c_per_repeat": rep, "single_lesion_harrell_c": sub, "best_fusion": best,
           "E1_internal_supported": bool(e1), "E3_internal_supported": bool(e3)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fusion.json").write_text(json.dumps(res, indent=1))

    lines = ["# Track E – paired CT + clinical fusion (WAW-TACE, internal, E1 + E3)", "",
             f"n = {n}, deaths = {int(e.sum())}. 10 x 5-fold CV, identical folds, out-of-fold predictions. "
             f"CT block = 4 shape/volume features + {N_PC} PCA components of {tex.shape[1]} tumour intensity/texture "
             f"radiomics (arterial phase; source {tex_src}; PCA explains {evr.sum():.0%} of their variance, "
             "fitted inside each training fold). Pre-specification: script docstring.", "",
             "| model | Harrell C [95 % CI] | Uno C 3 y | AUC 1 y / 2 y / 3 y | cal. slope 1 / 2 / 3 y |",
             "|---|---|---|---|---|"]
    for m, s in summ.items():
        cs = s["calibration_slope"]
        lines.append(f"| {m} | {s['harrell_c']:.3f} [{s['harrell_c_ci95'][0]:.3f}, {s['harrell_c_ci95'][1]:.3f}] | "
                     f"{s['uno_c_3y']:.3f} | {s['auc_1y']:.3f} / {s['auc_2y']:.3f} / {s['auc_3y']:.3f} | "
                     f"{cs['1y']} / {cs['2y']} / {cs['3y']} |")
    lines += ["", "Paired bootstrap 95 % CI of the C-index difference:", ""]
    lines += [f"- {k}: [{v[0]:+.3f}, {v[1]:+.3f}]" for k, v in delta.items()]
    lines += [f"- per-repeat dC {k}: mean {np.mean(v):+.4f}, range [{min(v):+.4f}, {max(v):+.4f}]"
              for k, v in rep.items()]
    lines += [f"- single-lesion subgroup Harrell C: {sub}", "",
              f"**E1 (internal): {'supported' if e1 else 'not supported'}** (best fusion = {best}; rule: lower 95 % CI "
              "of dC vs compact Cox > 0).",
              f"**E3 (internal): {'supported' if e3 else 'not supported'}** (rule: CI of dC late - early excludes 0).",
              "", "Texture radiomics are the supplied WAW-TACE extraction; the external test needs the same extraction "
              "rerun on HCC-TACE-Seg."]
    (OUT / "fusion.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
