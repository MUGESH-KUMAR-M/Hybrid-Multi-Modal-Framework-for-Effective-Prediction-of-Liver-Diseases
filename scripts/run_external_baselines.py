"""NAFLD baselines on the verified datasets (run prepare_external_datasets.py first).

    python scripts/run_external_baselines.py            # tabular + risk experiments
    python scripts/run_external_baselines.py --images   # also the frozen-DINOv2 Byra probe (CPU, ~5 min)

X1  NHANES (adults; excess alcohol, viral hepatitis and unreliable LSM excluded):
    (a) NAFLD = CAP >= 302 dB/m, everyone eligible;
    (b) fibrosis triage INSIDE NAFLD: F>=2 (LSM >= 8.2) and F>=3 (LSM >= 9.7) - the clinically used question.
    Develop on 2017-2018 (5-fold CV), freeze, test once on 2021-2023 (temporal external).
    Compared with fit-free scores (FLI, HSI; FIB-4 incl. its 1.3 / 2.67 cut-offs, NFS) and with
    decision-curve net benefit against "refer everyone".
X2  Olmsted cohort: future risk. (a) incident diagnosed NAFLD among controls,
    (b) NAFLD at baseline as a risk factor for incident diabetes / MI / stroke / death (Cox).
    Train/test split by matched set (case.id) so a case and its controls never straddle the split.
X3  NHANES III: NAFLD by ultrasound (moderate/severe, alcohol + viral excluded) at baseline vs
    all-cause / CVD mortality over ~27 years (Cox).
X4  (--images) Byra steatosis probe, grouped by patient (patient-level AUROC).
X5  Wuhan (China, ultrasound NAFLD, age >= 40): NHANES-trained marker model (only the markers both datasets
    share; age in the same 10-year bands) tested on Wuhan non-drinkers (strict NAFLD) and on everyone.
    Compared with HSI and with a Wuhan-internal CV model (ceiling).

All numbers are unweighted (NHANES survey weights not applied): they describe model performance in
these samples, not US population prevalence. Model probabilities are not clinical risk estimates.
Outputs: results/external/baselines.json and results/external/baselines.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PROC = REPO / "data" / "archive_unpaired" / "processed" / "nafld_cohorts"
RAW = REPO / "data" / "archive_unpaired" / "raw"
OUT = REPO / "results" / "external"
SEED = 42
N_BOOT = 1000

MENDELEY11 = ["age", "sex", "bmi", "waist_cm", "alt", "ast", "glucose", "cholesterol", "ldl", "hdl", "triglycerides"]
EXTENDED = MENDELEY11 + ["ggt", "alp", "albumin", "platelets", "hba1c"]


def boot_auc(y, p, n=N_BOOT, seed=SEED):
    y, p = np.asarray(y), np.asarray(p)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return round(float(roc_auc_score(y, p)), 3), [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)], int(ok.sum())


def calib(y, p):
    """Calibration-in-the-large and slope (logistic recalibration on the logit)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6).fit(lp, y).coef_[0, 0]
    citl = float(np.mean(y) - np.mean(p))
    return round(float(slope), 3), round(citl, 4)


def net_benefit(y, p, thresholds=(0.1, 0.2, 0.3)):
    """Decision-curve net benefit (Vickers 2006) of 'refer if p >= t' vs referring everyone."""
    y, p = np.asarray(y), np.asarray(p); n = len(y); prev = y.mean()
    out = {}
    for t in thresholds:
        tp = ((p >= t) & (y == 1)).sum() / n; fp = ((p >= t) & (y == 0)).sum() / n
        out[str(t)] = {"model": round(float(tp - fp * t / (1 - t)), 4),
                       "refer_all": round(float(prev - (1 - prev) * t / (1 - t)), 4)}
    return out


def models():
    lr = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                       LogisticRegression(max_iter=5000, C=1.0))
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                        l2_regularization=1.0, random_state=SEED)
    return {"logistic": lr, "hist_gb": gb}


# ------------------------------------------------------------------ X1
def x1_nhanes():
    dev = pd.read_csv(PROC / "nhanes_2017_2018.csv"); ext = pd.read_csv(PROC / "nhanes_2021_2023.csv")
    dev, ext = dev[dev.analysis_eligible == 1], ext[ext.analysis_eligible == 1]
    res = {"n_dev": int(len(dev)), "n_ext": int(len(ext)), "tasks": {}}
    tasks = {"NAFLD (CAP>=302), all eligible adults": ("steatosis_s1", ["fli", "hsi"], False),
             "F>=2 (LSM>=8.2) within NAFLD": ("fibrosis_f2", ["fib4", "nfs"], True),
             "F>=3 (LSM>=9.7) within NAFLD": ("fibrosis_f3", ["fib4", "nfs"], True)}
    for tname, (target, scores, in_nafld) in tasks.items():
        D, E = (dev[dev.steatosis_s1 == 1], ext[ext.steatosis_s1 == 1]) if in_nafld else (dev, ext)
        yd, ye = D[target].values.astype(int), E[target].values.astype(int)
        t = {"n_dev": int(len(D)), "n_ext": int(len(E)), "prevalence_dev": round(float(yd.mean()), 3),
             "prevalence_ext": round(float(ye.mean()), 3), "rows": []}
        for fs_name, fs in (("mendeley_11_markers", MENDELEY11), ("extended_16_markers", EXTENDED)):
            for mname, m in models().items():
                cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
                oof = cross_val_predict(m, D[fs], yd, cv=cv, method="predict_proba")[:, 1]
                m.fit(D[fs], yd)
                pe = m.predict_proba(E[fs])[:, 1]
                a_cv, ci_cv, _ = boot_auc(yd, oof); a_ex, ci_ex, n_ex = boot_auc(ye, pe)
                slope, citl = calib(ye, pe)
                # threshold fixed on development OOF (Youden), applied unchanged to the external set
                grid = np.quantile(oof, np.linspace(0.01, 0.99, 197))
                thr = grid[np.argmax([((oof >= g) & (yd == 1)).sum() / yd.sum() + ((oof < g) & (yd == 0)).sum() / (yd == 0).sum() for g in grid])]
                sens = float(((pe >= thr) & (ye == 1)).sum() / ye.sum()); spec = float(((pe < thr) & (ye == 0)).sum() / (ye == 0).sum())
                t["rows"].append({"features": fs_name, "model": mname, "auroc_dev_cv": a_cv, "auroc_dev_ci": ci_cv,
                                  "auroc_external": a_ex, "auroc_external_ci": ci_ex,
                                  "brier_external": round(float(brier_score_loss(ye, pe)), 4),
                                  "calibration_slope_external": slope, "calibration_in_the_large_external": citl,
                                  "threshold_from_dev": round(float(thr), 3),
                                  "sens_external": round(sens, 3), "spec_external": round(spec, 3),
                                  "net_benefit_external": net_benefit(ye, pe)})
        for s in scores:
            a, ci, n = boot_auc(ye, E[s].values)
            t["rows"].append({"features": f"fit-free score {s.upper()}", "model": "-", "auroc_external": a,
                              "auroc_external_ci": ci, "n_scored": n})
        if in_nafld:   # guideline rule (EASL-EASD-EASO 2024): FIB-4 < 1.3 rules out advanced fibrosis
            f = E.fib4.values; ok = ~np.isnan(f)
            for cut in (1.3, 2.67):
                pos = f[ok] >= cut; yy = ye[ok]
                t["rows"].append({"features": f"FIB-4 >= {cut}", "model": "rule", "auroc_external": "-",
                                  "auroc_external_ci": "-", "n_scored": int(ok.sum()),
                                  "sens_external": round(float((pos & (yy == 1)).sum() / yy.sum()), 3),
                                  "spec_external": round(float((~pos & (yy == 0)).sum() / (yy == 0).sum()), 3)})
        res["tasks"][tname] = t
    return res


# ------------------------------------------------------------------ X5 Wuhan external
SHARED = ["age", "sex", "bmi", "alt", "ast", "platelets", "glucose", "cholesterol", "hdl", "ldl", "triglycerides"]


def _band_age(a):
    return pd.cut(a, [39.99, 49.99, 59.99, 69.99, 79.99], labels=[45.0, 55.0, 65.0, 75.0]).astype(float)


def x5_wuhan():
    f = PROC / "wuhan_nafld.csv"
    if not f.exists():
        return {"skipped": "data/archive_unpaired/raw/wuhan_nafld missing or checksum mismatch (manual download)"}
    w = pd.read_csv(f)
    dev = pd.read_csv(PROC / "nhanes_2017_2018.csv")
    dev = dev[(dev.analysis_eligible == 1) & dev.age.between(40, 79)].copy()
    dev["age"] = _band_age(dev.age)
    y = dev.steatosis_s1.values.astype(int)
    res = {"note": "train: NHANES 2017-18 adults 40-79 (CAP>=302 label); test: Wuhan ultrasound NAFLD. "
                   "Different reference standard and population -> discrimination transfers, calibration is not expected to.",
           "features": SHARED, "n_train": int(len(dev)), "prevalence_train": round(float(y.mean()), 3), "cohorts": {}}
    m = models()["logistic"].fit(dev[SHARED], y)
    for name, sub in (("strict_nafld_non_drinkers", w[w.nafld_strict_eligible == 1]), ("all_participants", w)):
        yt = sub.nafld_us.values.astype(int)
        p = m.predict_proba(sub[SHARED])[:, 1]
        a, ci, n = boot_auc(yt, p); slope, citl = calib(yt, p)
        ah, cih, _ = boot_auc(yt, sub.hsi.values)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        oof = cross_val_predict(models()["logistic"], sub[SHARED], yt, cv=cv, method="predict_proba")[:, 1]
        ai, cii, _ = boot_auc(yt, oof)
        res["cohorts"][name] = {"n": int(n), "prevalence": round(float(yt.mean()), 3),
                                "nhanes_model_auroc": a, "nhanes_model_auroc_ci": ci,
                                "nhanes_model_calibration_slope": slope, "nhanes_model_calibration_in_the_large": citl,
                                "hsi_auroc": ah, "hsi_auroc_ci": cih,
                                "wuhan_internal_cv_auroc": ai, "wuhan_internal_cv_auroc_ci": cii}
    return res


# ------------------------------------------------------------------ X2 / X3 (Cox)
def _cox(df, duration, event, covars, test_mask):
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index

    d = df[[duration, event] + covars].copy()
    for c in covars:
        if d[c].isna().any():
            d[c + "_missing"] = d[c].isna().astype(int)
            d[c] = d[c].fillna(d.loc[~test_mask, c].median())
    cols = [c for c in d.columns if c not in (duration, event)]
    tr, te = d[~test_mask], d[test_mask]
    cph = CoxPHFitter(penalizer=0.01).fit(tr, duration_col=duration, event_col=event)
    risk = cph.predict_partial_hazard(te[cols])
    c = concordance_index(te[duration], -risk, te[event])
    s = cph.summary
    hr = {k: [round(float(s.loc[k, "exp(coef)"]), 3), round(float(s.loc[k, "exp(coef) lower 95%"]), 3),
              round(float(s.loc[k, "exp(coef) upper 95%"]), 3)] for k in s.index if not k.endswith("_missing")}
    return cph, {"n_train": int(len(tr)), "n_test": int(len(te)), "events_train": int(tr[event].sum()),
                 "events_test": int(te[event].sum()), "c_index_test": round(float(c), 3), "hazard_ratios_95ci": hr}


def _calibration_at(cph, df, duration, event, covars, test_mask, horizon_days):
    """Predicted vs Kaplan-Meier observed risk at a horizon, by predicted-risk quintile (test set)."""
    from lifelines import KaplanMeierFitter

    d = df[[duration, event] + covars].copy()
    for c in covars:
        if d[c].isna().any():
            d[c + "_missing"] = d[c].isna().astype(int)
            d[c] = d[c].fillna(d.loc[~test_mask, c].median())
    te = d[test_mask]
    cols = [c for c in d.columns if c not in (duration, event)]
    pred = 1 - cph.predict_survival_function(te[cols], times=[horizon_days]).T.iloc[:, 0].values
    q = pd.qcut(pred, 5, labels=False, duplicates="drop")
    rows = []
    for k in np.unique(q):
        g = te[q == k]
        km = KaplanMeierFitter().fit(g[duration], g[event])
        rows.append({"quintile": int(k) + 1, "predicted": round(float(pred[q == k].mean()), 4),
                     "observed_km": round(float(1 - km.predict(horizon_days)), 4), "n": int(len(g))})
    return rows


def x2_olmsted():
    o = pd.read_csv(PROC / "olmsted_nafld.csv")
    n1 = o  # case.id grouping is needed for the split: rebuild it from the raw table
    import pyreadr
    raw = pyreadr.read_r(str(RAW / "olmsted_nafld" / "nafld.rda"))["nafld1"]
    o = o.merge(raw[["id", "case.id"]].rename(columns={"case.id": "set_id"}), on="id", how="left")
    rng = np.random.default_rng(SEED)
    sets = o.set_id.dropna().unique()
    test_sets = set(rng.choice(sets, size=int(0.3 * len(sets)), replace=False))
    o["test"] = o.set_id.isin(test_sets)
    res = {"note": "NAFLD = clinical diagnosis (under-ascertained in controls). Times in days.", "analyses": {}}
    covars = ["age", "sex", "bmi", "hdl", "sbp"]

    ctrl = o[(o.case == 0) & (o.prev_nafld == 0)].reset_index(drop=True)
    cph, r = _cox(ctrl, "t_nafld", "e_nafld", covars, ctrl.test.values)
    r["calibration_5y_test"] = _calibration_at(cph, ctrl, "t_nafld", "e_nafld", covars, ctrl.test.values, 5 * 365)
    res["analyses"]["incident_diagnosed_nafld_in_controls"] = r

    for ev in ("diabetes", "mi", "stroke", "heart_failure"):
        sub = o[o[f"prev_{ev}"] == 0].reset_index(drop=True)
        _, r = _cox(sub, f"t_{ev}", f"e_{ev}", ["case"] + covars, sub.test.values)
        res["analyses"][f"incident_{ev}_nafld_as_predictor"] = r
    _, r = _cox(o, "t_death", "death", ["case"] + covars, o.test.values)
    res["analyses"]["death_nafld_as_predictor"] = r
    return res


def x3_nhanes3():
    d = pd.read_csv(PROC / "nhanes3.csv")
    d = d[d.analysis_eligible == 1].reset_index(drop=True)
    d["fib4_ge_2_67"] = (d.fib4 >= 2.67).astype(float).where(d.fib4.notna())
    rng = np.random.default_rng(SEED)
    test = rng.random(len(d)) < 0.3
    res = {"n": int(len(d)), "median_followup_years": round(float(d.followup_months.median() / 12), 1), "analyses": {}}
    for ev in ("died", "cvd_death"):
        for name, cov in (("nafld_age_sex", ["nafld_us", "age", "sex"]),
                          ("nafld_fib4_age_sex", ["nafld_us", "fib4_ge_2_67", "age", "sex"])):
            _, r = _cox(d, "followup_months", ev, cov, test)
            res["analyses"][f"{ev}__{name}"] = r
    return res


# ------------------------------------------------------------------ X4 images
def x4_images():
    from src.models.backbone_extractor import extract_tokens

    feat_dir = REPO / "data/archive_unpaired/processed/features"; feat_dir.mkdir(parents=True, exist_ok=True)
    res = {"backbone": "DINOv2 ViT-S/14 (frozen), preprocessing inner+clean, linear probe"}
    # (the AUL focal-lesion probe was removed 2026-12-02: AUL is not NAFLD data)

    def feats(name, paths):
        f = feat_dir / f"{name}_dinov2_inner_clean.npy"
        if not f.exists():
            np.save(f, extract_tokens("dinov2", paths, preproc="inner+clean", t_out=4, batch=16).mean(1))
        return np.load(f)

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1, class_weight="balanced"))
    by = pd.read_csv(PROC / "byra_frames.csv")
    Xb = feats("byra", [RAW / "byra" / "frames" / p for p in by.path])
    yb, gb = by.steatosis.values, by.patient_id.values
    rows = []
    for rep in range(5):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + rep)
        p = cross_val_predict(probe, Xb, yb, cv=cv, groups=gb, method="predict_proba")[:, 1]
        pp = pd.DataFrame({"pid": gb, "y": yb, "p": p}).groupby("pid").mean()     # patient-level: mean of 10 frames
        rows.append(roc_auc_score(pp.y, pp.p))
    res["byra_steatosis"] = {"patients": int(len(np.unique(gb))), "frames": int(len(yb)),
                             "patient_level_auroc_mean": round(float(np.mean(rows)), 3),
                             "patient_level_auroc_range": [round(float(min(rows)), 3), round(float(max(rows)), 3)],
                             "note": "grouped by patient; 55 patients -> wide uncertainty"}
    return res


def to_markdown(r: dict) -> str:
    L = ["# NAFLD baselines on the verified datasets", "",
         "Generated by `scripts/run_external_baselines.py`. Unweighted NHANES analyses; model outputs are "
         "not clinical risk estimates.", ""]
    x1 = r["X1_nhanes"]
    L += [f"## X1 NHANES: develop 2017-2018 (n={x1['n_dev']}), temporal test 2021-2023 (n={x1['n_ext']})", ""]
    for t, v in x1["tasks"].items():
        L += [f"### {t} - n dev {v['n_dev']}, ext {v['n_ext']}; prevalence dev {v['prevalence_dev']}, external {v['prevalence_ext']}", "",
              "| features | model | AUROC dev CV | AUROC external [95% CI] | Brier | cal. slope | sens/spec ext |",
              "|---|---|---|---|---|---|---|"]
        for row in v["rows"]:
            L.append(f"| {row['features']} | {row['model']} | {row.get('auroc_dev_cv', '-')} | "
                     f"{row['auroc_external']} {row['auroc_external_ci']} | {row.get('brier_external', '-')} | "
                     f"{row.get('calibration_slope_external', '-')} | "
                     f"{row.get('sens_external', '-')}/{row.get('spec_external', '-')} |")
        nb = [(row["features"], row["model"], row["net_benefit_external"]) for row in v["rows"] if "net_benefit_external" in row]
        if nb:
            L += ["Net benefit on the external set (model / refer-all) at threshold 0.1, 0.2, 0.3: " +
                  "; ".join(f"{f} {m}: " + ", ".join(f"{x['model']}/{x['refer_all']}" for x in d.values()) for f, m, d in nb), ""]
        L.append("")
    for key, title in (("X2_olmsted", "X2 Olmsted NAFLD cohort (Cox, split by matched set)"),
                       ("X3_nhanes3", "X3 NHANES III ultrasound NAFLD and mortality (Cox)")):
        L += [f"## {title}", "", "| analysis | n test | events test | C-index test | hazard ratios [95% CI] |", "|---|---|---|---|---|"]
        for a, v in r[key]["analyses"].items():
            hr = "; ".join(f"{k} {x[0]} [{x[1]}, {x[2]}]" for k, x in v["hazard_ratios_95ci"].items())
            L.append(f"| {a} | {v['n_test']} | {v['events_test']} | {v['c_index_test']} | {hr} |")
        L.append("")
    cal = r["X2_olmsted"]["analyses"]["incident_diagnosed_nafld_in_controls"].get("calibration_5y_test")
    if cal:
        L += ["5-year calibration, incident diagnosed NAFLD (test sets):", "", "| quintile | predicted | observed (KM) | n |", "|---|---|---|---|"]
        L += [f"| {c['quintile']} | {c['predicted']} | {c['observed_km']} | {c['n']} |" for c in cal] + [""]
    x5 = r.get("X5_wuhan", {})
    if "cohorts" in x5:
        L += ["## X5 Wuhan external test (NHANES-trained, shared markers)", "", x5["note"], "",
              "| cohort | n | prevalence | NHANES model AUROC [95% CI] | cal. slope | cal.-in-the-large | HSI AUROC | Wuhan-internal CV AUROC (ceiling) |",
              "|---|---|---|---|---|---|---|---|"]
        for c, v in x5["cohorts"].items():
            L.append(f"| {c} | {v['n']} | {v['prevalence']} | {v['nhanes_model_auroc']} {v['nhanes_model_auroc_ci']} | "
                     f"{v['nhanes_model_calibration_slope']} | {v['nhanes_model_calibration_in_the_large']} | "
                     f"{v['hsi_auroc']} {v['hsi_auroc_ci']} | {v['wuhan_internal_cv_auroc']} {v['wuhan_internal_cv_auroc_ci']} |")
        L.append("")
    if "X4_images" in r:
        L += ["## X4 Byra steatosis image probe", "", "```", json.dumps(r["X4_images"], indent=1), "```"]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    r = {"X1_nhanes": x1_nhanes(), "X2_olmsted": x2_olmsted(), "X3_nhanes3": x3_nhanes3(), "X5_wuhan": x5_wuhan()}
    if a.images:
        r["X4_images"] = x4_images()
    elif (OUT / "baselines.json").exists():
        old = json.loads((OUT / "baselines.json").read_text())
        if "X4_images" in old:
            r["X4_images"] = {k: v for k, v in old["X4_images"].items() if not k.startswith("aul")}
    (OUT / "baselines.json").write_text(json.dumps(r, indent=2))
    (OUT / "baselines.md").write_text(to_markdown(r))
    print(to_markdown(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
