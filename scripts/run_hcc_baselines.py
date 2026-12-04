"""Track E baseline: how well do existing prognostic scores and a pre-treatment clinical Cox model predict overall
survival after the first TACE in WAW-TACE (development cohort, internal validation only)?

  * fit-free scores (HAP, mHAP-II, ALBI-TAE, six-and-twelve, BCLC, Child-Pugh): Harrell's C, 1,000x bootstrap CI
  * clinical Cox (penalised), pre-treatment inputs from src/hcc/registry.py only: 10 x repeated 5-fold CV, OOF C
  * the same for the single-lesion subgroup (HCC-TACE-Seg contains only single tumours)
Writes results/hcc_tace/baselines.{json,md}. External validation comes later, once, on HCC-TACE-Seg.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.hcc import registry  # noqa: E402

RAW = REPO / "data/raw/waw_tace/clinical_data_wawtace_v2_15_07_2024.xlsx"
OUT = REPO / "results/hcc_tace"
SEED, N_BOOT, N_REP = 42, 1000, 10
SCORES = {"HAP": "hap_score", "mHAP-II": "mhap_2", "ALBI-TAE": "albi_tae", "six-and-twelve (continuous)": "6_12",
          "six-and-twelve (0/1/2)": "6_12_score", "BCLC (A/B)": "bclc", "Child-Pugh (A/B)": "cps"}


def features(d: pd.DataFrame) -> pd.DataFrame:
    """Pre-treatment clinical inputs only (log for skewed labs)."""
    x = pd.DataFrame(index=d.index)
    x["age"] = d.age
    x["female"] = d.gender_woman
    for e in ("etiology_HCV", "etiology_HBV", "etiology_alcoholic"):
        x[e] = d[e]
    x["lesions_number"] = d.lesions_number
    x["log_lesion1_diameter"] = np.log(d.lesion1_diameter)
    for lab in ("lab_albumin", "lab_bilirubin", "lab_afp", "lab_creatinine", "lab_alt"):
        x[f"log_{lab}"] = np.log(d[lab].clip(lower=0.01))
    x["lab_inr"] = d.lab_inr
    x["child_pugh_b"] = d.cps - 1
    x["bclc_b"] = d.bclc
    sources = {"age", "gender_woman", "etiology_HCV", "etiology_HBV", "etiology_alcoholic", "lesions_number",
               "lesion1_diameter", "lab_albumin", "lab_bilirubin", "lab_afp", "lab_creatinine", "lab_alt", "lab_inr",
               "cps", "bclc"}
    assert sources <= set(registry.WAW_INPUTS_CLINICAL) and not sources & set(registry.WAW_FORBIDDEN_AS_INPUT)
    return x


def harrell(time, event, risk) -> float:
    return concordance_index(time, -np.asarray(risk), event)       # higher risk -> shorter survival


def boot_c(time, event, risk, rng):
    n, cs = len(time), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if event[i].sum() > 1:
            cs.append(harrell(time[i], event[i], risk[i]))
    return [round(float(np.percentile(cs, 2.5)), 3), round(float(np.percentile(cs, 97.5)), 3)]


def cv_cox(x: pd.DataFrame, time, event):
    per_rep, oof_all = [], None
    for r in range(N_REP):
        oof = np.zeros(len(x))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(x, event):
            keep = x.columns[x.iloc[tr].std() > 1e-9]                # drop columns constant in this fold
            mu, sd = x.iloc[tr][keep].mean(), x.iloc[tr][keep].std()
            df = ((x.iloc[tr][keep] - mu) / sd).assign(T=time[tr], E=event[tr])
            m = CoxPHFitter(penalizer=0.1, l1_ratio=0.0).fit(df, "T", "E")
            oof[te] = m.predict_partial_hazard((x.iloc[te][keep] - mu) / sd).values
        per_rep.append(harrell(time, event, oof))
        oof_all = oof if oof_all is None else oof_all + oof
    return per_rep, oof_all / N_REP


def analyse(d: pd.DataFrame, rng) -> dict:
    time, event = d.survival_time.to_numpy(float), d.death.to_numpy(int)
    res = {"n": int(len(d)), "deaths": int(event.sum()), "median_follow_up_days": float(np.median(time)), "scores": {}}
    for name, col in SCORES.items():
        ok = d[col].notna().to_numpy()
        r = d[col].to_numpy(float)
        res["scores"][name] = {"c_index": round(harrell(time[ok], event[ok], r[ok]), 3),
                               "ci95": boot_c(time[ok], event[ok], r[ok], rng), "n": int(ok.sum())}
    per_rep, oof = cv_cox(features(d), time, event)
    res["clinical_cox_cv"] = {"c_index_mean": round(float(np.mean(per_rep)), 3),
                              "c_index_range_over_repeats": [round(min(per_rep), 3), round(max(per_rep), 3)],
                              "pooled_oof_ci95": boot_c(time, event, oof, rng),
                              "features": list(features(d).columns)}
    return res


def main():
    d = pd.read_excel(RAW)
    rng = np.random.default_rng(SEED)
    out = {"cohort": "WAW-TACE (internal only)", "endpoint": "overall survival from first TACE",
           "all": analyse(d, rng), "single_lesion": analyse(d[d.lesions_number == 1].reset_index(drop=True), rng)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baselines.json").write_text(json.dumps(out, indent=1))
    lines = ["# Track E baselines – WAW-TACE, overall survival after first TACE (internal only)", "",
             "Harrell's C (higher = better ranking of who dies sooner); 1,000x bootstrap 95 % CI. "
             "Clinical Cox: penalised, pre-treatment inputs only, 10 x repeated 5-fold CV (out-of-fold).", ""]
    for key, label in (("all", "All patients"), ("single_lesion", "Single lesion (as in HCC-TACE-Seg)")):
        r = out[key]
        lines += [f"## {label}: n = {r['n']}, deaths = {r['deaths']}", "", "| predictor | C-index [95% CI] |", "|---|---|"]
        for name, s in sorted(r["scores"].items(), key=lambda kv: -kv[1]["c_index"]):
            lines.append(f"| {name} (fit-free) | {s['c_index']} [{s['ci95'][0]}, {s['ci95'][1]}] |")
        c = r["clinical_cox_cv"]
        lines += [f"| **Clinical Cox, CV** | **{c['c_index_mean']}** (repeats {c['c_index_range_over_repeats'][0]}–"
                  f"{c['c_index_range_over_repeats'][1]}; pooled OOF CI {c['pooled_oof_ci95'][0]}–{c['pooled_oof_ci95'][1]}) |", ""]
    (OUT / "baselines.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
