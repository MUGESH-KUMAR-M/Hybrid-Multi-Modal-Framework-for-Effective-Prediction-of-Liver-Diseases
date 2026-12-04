"""Track E: the TRANSPORT model (pre-specified 2026-12-04, plan §11) – internal validation on WAW-TACE + frozen bundle.

Why: HCC-TACE-Seg has no albumin/bilirubin (ALBI impossible) and tumour size for only 53/105 patients, so the external
model must use inputs both cohorts have, measured the same way:
  child_pugh_bc           Child-Pugh class B or C (vs A)               WAW cps == 2      | TCIA cps in {B, C}
  log10_afp               log10 AFP (ng/mL, floored at 1)              WAW lab_afp       | TCIA afp
  log2_mask_diameter      log2 largest axial tumour diameter (mm) FROM THE CT MASK, same code for both cohorts
                          (src/hcc/ct_measure.py)                     – the CT modality's input
  multifocal              >= 2 lesions                                 WAW lesions_number | TCIA tumor_nodul
Compared internally (identical 10 x 5-fold CV as run_hcc_clinical_model.py):
  transport Cox (mask diameter) | transport Cox (radiologist diameter) | compact Cox (ALBI; not transportable) | mHAP-II
The bundle is then fitted on all WAW-TACE patients and frozen (SHA-256 recorded). HCC-TACE-Seg outcomes are NOT
opened here: the external run happens once, after every model that goes to the external test is frozen.
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from src.hcc.clinical_model import FEATURE_SETS, HORIZONS_DAYS, design, fit_cox, raw_from_waw  # noqa: E402
from run_hcc_clinical_model import (N_REP, SEED, boot_ci, boot_delta, calibration, choose_penalty,  # noqa: E402
                                    cox_predict, metrics)

warnings.filterwarnings("ignore")
RAW = REPO / "data/raw/waw_tace/clinical_data_wawtace_v2_15_07_2024.xlsx"
MEAS = REPO / "data/processed/hcc_tace/waw_ct_measurements.csv"
OUT = REPO / "results/hcc_tace"
TRANSPORT = ["child_pugh_bc", "log10_afp", "log2_mask_diameter", "multifocal"]
TRANSPORT_RAD = ["child_pugh_bc", "log10_afp", "log2_largest_diameter", "multifocal"]


def waw_matrix(d: pd.DataFrame) -> pd.DataFrame:
    x = design(raw_from_waw(d))
    m = pd.read_csv(MEAS).set_index("PATPRI").reindex(d.PATPRI.values)
    x["child_pugh_bc"] = (d.cps.to_numpy() >= 2).astype(float)
    x["log2_mask_diameter"] = np.log2(m.max_axial_diameter_mm.to_numpy())
    return x


def transport_features(child_pugh_bc, afp_ng_ml, mask_diameter_mm, multifocal) -> pd.DataFrame:
    """The one mapping used for BOTH cohorts at prediction time."""
    return pd.DataFrame({"child_pugh_bc": np.asarray(child_pugh_bc, float),
                         "log10_afp": np.log10(np.clip(np.asarray(afp_ng_ml, float), 1, None)),
                         "log2_mask_diameter": np.log2(np.asarray(mask_diameter_mm, float)),
                         "multifocal": np.asarray(multifocal, float)})


def freeze(x: pd.DataFrame, t, e, pen: float) -> dict:
    mu, sd = x.mean(), x.std()
    m = fit_cox((x - mu) / sd, t, e, pen)
    s0 = m.baseline_survival_
    base = {h: float(s0[s0.index <= d].iloc[-1, 0]) for h, d in HORIZONS_DAYS.items()}
    lp = ((x - mu) / sd).values @ m.params_.values
    return {"model": "Track E transport Cox", "features": TRANSPORT, "mean": mu.round(6).to_dict(),
            "sd": sd.round(6).to_dict(), "coef_per_sd": m.params_.round(6).to_dict(),
            "hazard_ratio_per_sd": np.exp(m.params_).round(3).to_dict(), "penalizer": pen,
            "baseline_survival_at_mean": base, "train_n": int(len(x)), "train_events": int(e.sum()),
            "train_lp_percentiles": np.percentile(lp, np.arange(0, 101, 10)).round(4).tolist(),
            "training_ranges_p1_p99": {c: np.percentile(x[c], [1, 99]).round(3).tolist() for c in TRANSPORT},
            "note": "WAW-TACE only. Diameter from the CT tumour mask (src/hcc/ct_measure.py). Frozen before any "
                    "HCC-TACE-Seg outcome is opened."}


def main():
    d = pd.read_excel(RAW)
    x = waw_matrix(d)
    miss = int(x.log2_mask_diameter.isna().sum())
    t, e, n = d.survival_time.to_numpy(float), d.death.to_numpy(int), len(d)
    sets = {"transport Cox (CT-mask diameter)": TRANSPORT, "transport Cox (radiologist diameter)": TRANSPORT_RAD,
            "compact Cox (ALBI)": FEATURE_SETS["compact"], "mHAP-II": None}
    per_rep = {m: [] for m in sets}; oof_r = {m: np.zeros(n) for m in sets}
    oof_s = {m: np.zeros((n, 3)) for m in sets}; pens = {m: [] for m in sets}
    for r in range(N_REP):
        rr = {m: np.zeros(n) for m in sets}; rs = {m: np.zeros((n, 3)) for m in sets}
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(x, e)):
            for m, fs in sets.items():
                sx = d[["mhap_2"]].rename(columns={"mhap_2": "score"}) if fs is None else x[fs]
                sx = sx.fillna(sx.iloc[tr].median())
                pen = 0.0 if fs is None else choose_penalty(sx.iloc[tr].reset_index(drop=True), t[tr], e[tr],
                                                             SEED + 100 * r + k)
                pens[m].append(pen)
                rr[m][te], rs[m][te] = cox_predict(sx.iloc[tr], t[tr], e[tr], sx.iloc[te], pen)
        for m in sets:
            per_rep[m].append(metrics(t, e, rr[m], rs[m]))
            oof_r[m] += rr[m] / N_REP; oof_s[m] += rs[m] / N_REP
        print(f"repeat {r + 1}/{N_REP}", flush=True)

    rng = np.random.default_rng(SEED)
    summ = {}
    for m in sets:
        df = pd.DataFrame(per_rep[m]).drop(columns="ibs_3y")
        summ[m] = {k: round(float(df[k].mean()), 3) for k in df.columns}
        summ[m]["harrell_c_ci95"] = [round(v, 3) for v in boot_ci(t, e, oof_r[m], rng)]
        summ[m]["calibration_slope"] = {h: round(v["calibration_slope"], 2)
                                        for h, v in calibration(t, e, oof_s[m]).items()}
        summ[m]["penalty_median"] = float(np.median(pens[m]))
    tm = "transport Cox (CT-mask diameter)"
    delta = {f"{tm} vs {b}": [round(v, 3) for v in boot_delta(t, e, oof_r[tm], oof_r[b], rng)]
             for b in ("transport Cox (radiologist diameter)", "compact Cox (ALBI)", "mHAP-II")}
    single = (d.lesions_number == 1).to_numpy()
    sub = {m: round(concordance_index(t[single], -oof_r[m][single], e[single]), 3) for m in sets}
    mm = pd.read_csv(MEAS).set_index("PATPRI").reindex(d.PATPRI.values)
    diam_agree = round(float(pd.Series(mm.max_axial_diameter_mm.values).corr(
        pd.Series(d.lesion1_diameter.values), method="spearman")), 3)

    xf = x[TRANSPORT].fillna(x[TRANSPORT].median())
    pen = choose_penalty(xf.reset_index(drop=True), t, e, SEED)
    bundle = freeze(xf, t, e, pen)
    OUT.mkdir(parents=True, exist_ok=True)
    bpath = OUT / "transport_cox_bundle.json"
    bpath.write_text(json.dumps(bundle, indent=1))
    digest = hashlib.sha256(bpath.read_bytes()).hexdigest()

    res = {"n": n, "events": int(e.sum()), "mask_diameter_missing": miss,
           "spearman_mask_vs_radiologist_diameter": diam_agree, "models": summ, "delta_c_ci95": delta,
           "single_lesion_harrell_c": sub, "frozen_bundle": str(bpath.relative_to(REPO)), "frozen_bundle_sha256": digest}
    (OUT / "transport_model.json").write_text(json.dumps(res, indent=1))
    lines = ["# Track E – transport model (WAW-TACE internal validation; bundle frozen for HCC-TACE-Seg)", "",
             f"n = {n}, deaths = {int(e.sum())}. 10 x 5-fold CV, identical folds. Inputs: Child-Pugh B/C, log10 AFP, "
             f"log2 tumour diameter from the CT mask, multifocal. Mask diameter missing: {miss} (training-fold median). "
             f"Mask vs radiologist diameter: Spearman {diam_agree}.", "",
             "| model | Harrell C [95 % CI] | Uno C 3 y | AUC 1 y / 2 y / 3 y | cal. slope 1 / 2 / 3 y |",
             "|---|---|---|---|---|"]
    for m, s in summ.items():
        cs = s["calibration_slope"]
        lines.append(f"| {m} | {s['harrell_c']:.3f} [{s['harrell_c_ci95'][0]:.3f}, {s['harrell_c_ci95'][1]:.3f}] | "
                     f"{s['uno_c_3y']:.3f} | {s['auc_1y']:.3f} / {s['auc_2y']:.3f} / {s['auc_3y']:.3f} | "
                     f"{cs['1y']} / {cs['2y']} / {cs['3y']} |")
    lines += ["", "Paired bootstrap 95 % CI of the C-index difference:", ""]
    lines += [f"- {k}: [{v[0]:+.3f}, {v[1]:+.3f}]" for k, v in delta.items()]
    lines += [f"- single-lesion subgroup Harrell C: {sub}", "",
              f"Frozen bundle: `{res['frozen_bundle']}`, SHA-256 `{digest}`. Hazard ratios per SD: "
              f"{bundle['hazard_ratio_per_sd']}. HCC-TACE-Seg outcomes not opened."]
    (OUT / "transport_model.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
