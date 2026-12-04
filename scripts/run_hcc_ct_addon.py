"""Track E, hypothesis E1 (internal): does quantitative CT add to the compact clinical Cox model? (WAW-TACE)

Paired data only: CT-derived features and clinical inputs come from the same 233 patients.

Pre-specified before any outcome was looked at (2026-12-04), fixed for transport to HCC-TACE-Seg:
  CT features (shape/volume only: phase-robust, and computable on HCC-TACE-Seg from its liver + tumour DICOM-SEG;
  spleen needs an organ segmentation there, e.g. TotalSegmentator, the tool family WAW-TACE used):
    log2_tumour_volume      largest liver tumour, mesh volume (mm^3)
    tumour_sphericity       largest liver tumour (irregular margins are an adverse sign)
    log2_liver_volume
    log2_spleen_volume      portal-hypertension surrogate
    (tumour/liver ratio dropped: in a log-linear Cox it is exactly log tumour - log liver, i.e. already covered)
  Per patient: median over the available CT phases (organ volumes agree across phases, median CV 1.4 %);
  a volume of 0 = failed segmentation -> missing. Missing values: training-fold median (inside CV).
  Source: the radiomics table supplied with WAW-TACE (our own extraction comes with the CT branch; plan §3.5).

Models (identical 10 x 5-fold CV as scripts/run_hcc_clinical_model.py; penalty chosen in inner CV):
  compact Cox (reference) | CT-only Cox | compact + CT Cox (early fusion) | mHAP-II (context)
E1 (internal) is supported if the paired-bootstrap 95 % CI of dC (compact + CT - compact) has lower bound > 0.
The confirmatory E1 test stays the single external run on HCC-TACE-Seg.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from src.hcc.clinical_model import FEATURE_SETS, design, raw_from_waw  # noqa: E402
from run_hcc_clinical_model import (N_REP, SEED, boot_ci, boot_delta, calibration, choose_penalty,  # noqa: E402
                                    cox_predict, metrics)

RAW = REPO / "data/raw/waw_tace/clinical_data_wawtace_v2_15_07_2024.xlsx"
RAD = REPO / "data/raw/waw_tace/radiomics_data_wawtace_09_05_2024.xlsx"
OUT = REPO / "results/hcc_tace"
CT_FEATURES = ["log2_tumour_volume", "tumour_sphericity", "log2_liver_volume", "log2_spleen_volume",
               ]
T = "largest_liver_tumor_shape_"


def ct_features(rad: pd.DataFrame) -> pd.DataFrame:
    cols = {T + "MeshVolume": "tumour", T + "Sphericity": "sph", "liver_shape_MeshVolume": "liver",
            "spleen_shape_MeshVolume": "spleen"}
    s = rad[["PATPRI"] + list(cols)].rename(columns=cols)
    for c in ("tumour", "liver", "spleen"):
        s.loc[s[c] <= 0, c] = np.nan
    m = s.groupby("PATPRI").median()
    return pd.DataFrame({
        "log2_tumour_volume": np.log2(m.tumour), "tumour_sphericity": m.sph,
        "log2_liver_volume": np.log2(m.liver), "log2_spleen_volume": np.log2(m.spleen),
    })


def impute(xtr: pd.DataFrame, xte: pd.DataFrame):
    med = xtr.median()
    return xtr.fillna(med), xte.fillna(med)


def main():
    d = pd.read_excel(RAW)
    ct = ct_features(pd.read_excel(RAD)).reindex(d.PATPRI.values).reset_index(drop=True)
    x = pd.concat([design(raw_from_waw(d)), ct], axis=1)
    t, e, n = d.survival_time.to_numpy(float), d.death.to_numpy(int), len(d)
    sets = {"compact Cox": FEATURE_SETS["compact"], "CT-only Cox": CT_FEATURES,
            "compact + CT Cox": FEATURE_SETS["compact"] + CT_FEATURES, "mHAP-II": None}
    missing = {c: int(ct[c].isna().sum()) for c in CT_FEATURES}
    per_rep = {m: [] for m in sets}; oof_r = {m: np.zeros(n) for m in sets}; oof_s = {m: np.zeros((n, 3)) for m in sets}
    pens = {m: [] for m in sets}
    for r in range(N_REP):
        rr = {m: np.zeros(n) for m in sets}; rs = {m: np.zeros((n, 3)) for m in sets}
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(x, e)):
            for m, fs in sets.items():
                if fs is None:
                    sx = d[["mhap_2"]].rename(columns={"mhap_2": "score"})
                    xtr, xte = impute(sx.iloc[tr], sx.iloc[te]); pen = 0.0
                else:
                    xtr, xte = impute(x[fs].iloc[tr], x[fs].iloc[te])
                    pen = choose_penalty(xtr.reset_index(drop=True), t[tr], e[tr], SEED + 100 * r + k)
                pens[m].append(pen)
                rr[m][te], rs[m][te] = cox_predict(xtr, t[tr], e[tr], xte, pen)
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
    delta = {
        "compact + CT vs compact": [round(v, 3) for v in boot_delta(t, e, oof_r["compact + CT Cox"], oof_r["compact Cox"], rng)],
        "compact + CT vs mHAP-II": [round(v, 3) for v in boot_delta(t, e, oof_r["compact + CT Cox"], oof_r["mHAP-II"], rng)],
        "CT-only vs mHAP-II": [round(v, 3) for v in boot_delta(t, e, oof_r["CT-only Cox"], oof_r["mHAP-II"], rng)],
    }
    rep_delta = [a["harrell_c"] - b["harrell_c"] for a, b in zip(per_rep["compact + CT Cox"], per_rep["compact Cox"])]
    single = (d.lesions_number == 1).to_numpy()
    sub = {m: round(concordance_index(t[single], -oof_r[m][single], e[single]), 3) for m in sets}
    e1 = delta["compact + CT vs compact"][0] > 0
    res = {"n": n, "events": int(e.sum()), "ct_missing": missing, "models": summ, "delta_c_ci95": delta,
           "delta_c_per_repeat": {"mean": round(float(np.mean(rep_delta)), 4),
                                  "range": [round(min(rep_delta), 4), round(max(rep_delta), 4)]},
           "single_lesion_harrell_c": sub, "E1_internal_supported": bool(e1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ct_addon.json").write_text(json.dumps(res, indent=1))

    lines = ["# Track E – does CT add to the clinical model? (WAW-TACE, internal, E1)", "",
             f"n = {n}, deaths = {int(e.sum())}. 10 x 5-fold CV, identical folds, out-of-fold predictions. "
             "CT = 4 pre-specified shape/volume features from the supplied radiomics (see script docstring). "
             f"Missing CT values (training-fold median): {missing}.", "",
             "| model | Harrell C [95 % CI] | Uno C 3 y | AUC 1 y / 2 y / 3 y | cal. slope 1 / 2 / 3 y |", "|---|---|---|---|---|"]
    for m, s in summ.items():
        cs = s["calibration_slope"]
        lines.append(f"| {m} | {s['harrell_c']:.3f} [{s['harrell_c_ci95'][0]:.3f}, {s['harrell_c_ci95'][1]:.3f}] | "
                     f"{s['uno_c_3y']:.3f} | {s['auc_1y']:.3f} / {s['auc_2y']:.3f} / {s['auc_3y']:.3f} | "
                     f"{cs['1y']} / {cs['2y']} / {cs['3y']} |")
    lines += ["", "Paired bootstrap 95 % CI of the C-index difference:", ""]
    lines += [f"- {k}: [{v[0]:+.3f}, {v[1]:+.3f}]" for k, v in delta.items()]
    lines += [f"- per-repeat dC (compact + CT - compact): mean {res['delta_c_per_repeat']['mean']:+.4f}, "
              f"range {res['delta_c_per_repeat']['range']}",
              f"- single-lesion subgroup Harrell C: {sub}", "",
              f"**E1 (internal): {'supported' if e1 else 'not supported'}** "
              "(rule: lower 95 % CI of dC compact + CT vs compact > 0). The confirmatory test is the single external run "
              "on HCC-TACE-Seg."]
    (OUT / "ct_addon.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
