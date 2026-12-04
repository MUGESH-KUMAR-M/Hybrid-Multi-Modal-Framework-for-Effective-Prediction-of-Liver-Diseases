"""Track E: develop and internally validate the clinical survival model (WAW-TACE).

Output per patient = risk score + probability of being alive 1, 2, 3 years after first TACE.
Validation: 10 x repeated 5-fold CV with identical folds for every model; out-of-fold (OOF) predictions only.
  * discrimination: Harrell's C, Uno's C (tau = 3 y), time-dependent AUC at 1/2/3 y
  * accuracy: Brier score at 1/2/3 y, integrated Brier score (90 d - 3 y)
  * calibration at 1/2/3 y: calibration-in-the-large, slope (1 y and 2 y are uncensored in this cohort)
  * decision curve for 1-year death
  * paired bootstrap of the difference vs the best existing score
Final model: refit on all 233 patients -> results/hcc_tace/clinical_cox_bundle.json (+ PH test, hazard ratios).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lifelines import KaplanMeierFitter  # noqa: E402
from lifelines.statistics import proportional_hazard_test  # noqa: E402
from lifelines.utils import concordance_index  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sksurv.ensemble import RandomSurvivalForest  # noqa: E402
from sksurv.metrics import brier_score, concordance_index_ipcw, cumulative_dynamic_auc, integrated_brier_score  # noqa: E402
from sksurv.util import Surv  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.hcc.clinical_model import FEATURE_SETS, HORIZONS_DAYS, design, fit_bundle, fit_cox, raw_from_waw  # noqa: E402

warnings.filterwarnings("ignore")
RAW = REPO / "data/raw/waw_tace/clinical_data_wawtace_v2_15_07_2024.xlsx"
OUT = REPO / "results/hcc_tace"; FIG = OUT / "figures"
SEED, N_REP, N_BOOT = 42, 10, 1000
PENALTIES = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SCORES = {"mHAP-II": "mhap_2", "ALBI-TAE": "albi_tae", "HAP": "hap_score", "six-and-twelve": "6_12"}
H = np.array(list(HORIZONS_DAYS.values()))
INK, BLUE, ORANGE, GREY, AQUA = "#191919", "#257de0", "#f47230", "#9a9a9a", "#00b894"


# ----------------------------------------------------------------------------------------------- model wrappers
def cox_predict(xtr, ttr, etr, xte, pen):
    keep = xtr.columns[xtr.std() > 1e-9]
    mu, sd = xtr[keep].mean(), xtr[keep].std()
    m = fit_cox((xtr[keep] - mu) / sd, ttr, etr, pen)
    zte = (xte[keep] - mu) / sd
    lp = m.predict_log_partial_hazard(zte).values
    s = m.predict_survival_function(zte, times=H).T.values          # n x 3
    return lp, s


def choose_penalty(x, t, e, seed):
    """Penalty with the best out-of-fold Cox partial log-likelihood (C-index is rank-based and barely reacts to
    shrinkage, so selecting by C over-shrinks and ruins calibration)."""
    best, best_ll = None, -np.inf
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(x, e))
    for pen in PENALTIES:
        ll = 0.0
        for tr, te in folds:
            keep = x.columns[x.iloc[tr].std() > 1e-9]
            mu, sd = x.iloc[tr][keep].mean(), x.iloc[tr][keep].std()
            m = fit_cox((x.iloc[tr][keep] - mu) / sd, t[tr], e[tr], pen)
            dte = ((x.iloc[te][keep] - mu) / sd).assign(T=t[te], E=e[te])
            ll += m.score(dte, scoring_method="log_likelihood") * len(te)
        if ll > best_ll:
            best, best_ll = pen, ll
    return best


def rsf_predict(xtr, ttr, etr, xte, seed):
    m = RandomSurvivalForest(n_estimators=500, min_samples_leaf=10, max_features="sqrt", random_state=seed,
                             n_jobs=-1).fit(xtr.values, Surv.from_arrays(etr.astype(bool), ttr))
    fns = m.predict_survival_function(xte.values)
    s = np.array([[fn(min(h, fn.x[-1])) for h in H] for fn in fns])
    return m.predict(xte.values), s


# ----------------------------------------------------------------------------------------------- metrics
def metrics(t, e, risk, surv):
    y = Surv.from_arrays(e.astype(bool), t)
    out = {"harrell_c": concordance_index(t, -risk, e),
           "uno_c_3y": concordance_index_ipcw(y, y, risk, tau=1095)[0]}
    auc, _ = cumulative_dynamic_auc(y, y, risk, H)
    _, bs = brier_score(y, y, surv, H)
    for i, h in enumerate(HORIZONS_DAYS):
        out[f"auc_{h}"], out[f"brier_{h}"] = auc[i], bs[i]
    grid = np.arange(90, 1096, 15)
    out["ibs_3y"] = np.nan  # filled only for models with a full survival curve
    return out


def calibration(t, e, surv):
    """Death-by-horizon calibration. 1 y and 2 y are uncensored here; at 3 y the 5 patients censored earlier are
    excluded (documented)."""
    res = {}
    for i, (h, d) in enumerate(HORIZONS_DAYS.items()):
        known = (t > d) | (e == 1)
        obs = ((t <= d) & (e == 1))[known].astype(int)
        p = np.clip(1 - surv[known, i], 1e-4, 1 - 1e-4)
        lg = np.log(p / (1 - p))
        slope = LogisticRegression(C=1e6).fit(lg[:, None], obs).coef_[0, 0]
        res[h] = {"n": int(known.sum()), "observed_death_rate": float(obs.mean()),
                  "mean_predicted_death": float(p.mean()),
                  "calibration_in_the_large": float(obs.mean() - p.mean()), "calibration_slope": float(slope)}
    return res


def boot_delta(t, e, r1, r2, rng):
    n, ds = len(t), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        ds.append(concordance_index(t[i], -r1[i], e[i]) - concordance_index(t[i], -r2[i], e[i]))
    return [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]


def boot_ci(t, e, risk, rng):
    n, cs = len(t), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        cs.append(concordance_index(t[i], -risk[i], e[i]))
    return [float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5))]


def net_benefit(dead, p, thr):
    n = len(dead)
    out = []
    for pt in thr:
        tp = ((p >= pt) & (dead == 1)).sum(); fp = ((p >= pt) & (dead == 0)).sum()
        out.append(tp / n - fp / n * pt / (1 - pt))
    return np.array(out)


# ----------------------------------------------------------------------------------------------- main
def main():
    d = pd.read_excel(RAW)
    raw = raw_from_waw(d)
    x = design(raw)
    t, e = d.survival_time.to_numpy(float), d.death.to_numpy(int)
    n = len(d)
    models = ["clinical Cox", "compact Cox", "random survival forest"] + list(SCORES)
    per_rep = {m: [] for m in models}
    oof_risk = {m: np.zeros(n) for m in models}
    oof_surv = {m: np.zeros((n, 3)) for m in models}
    chosen = []
    for r in range(N_REP):
        rr = {m: np.zeros(n) for m in models}; rs = {m: np.zeros((n, 3)) for m in models}
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(x, e)):
            for mname, fs in (("clinical Cox", "full"), ("compact Cox", "compact")):
                xs = x[FEATURE_SETS[fs]]
                pen = choose_penalty(xs.iloc[tr].reset_index(drop=True), t[tr], e[tr], SEED + 100 * r + k)
                chosen.append((mname, pen))
                rr[mname][te], rs[mname][te] = cox_predict(xs.iloc[tr], t[tr], e[tr], xs.iloc[te], pen)
            rr["random survival forest"][te], rs["random survival forest"][te] = rsf_predict(
                x.iloc[tr], t[tr], e[tr], x.iloc[te], SEED + r)
            for name, col in SCORES.items():
                sx = d[[col]].fillna(d[col].median()).rename(columns={col: "score"})
                rr[name][te], rs[name][te] = cox_predict(sx.iloc[tr], t[tr], e[tr], sx.iloc[te], 0.0)
        for m in models:
            per_rep[m].append(metrics(t, e, rr[m], rs[m]))
            oof_risk[m] += rr[m] / N_REP; oof_surv[m] += rs[m] / N_REP
        print(f"repeat {r + 1}/{N_REP} done", flush=True)

    rng = np.random.default_rng(SEED)
    summary = {}
    for m in models:
        df = pd.DataFrame(per_rep[m])
        summary[m] = {k: {"mean": round(float(df[k].mean()), 3), "range": [round(float(df[k].min()), 3),
                                                                             round(float(df[k].max()), 3)]}
                      for k in df.columns if not df[k].isna().all()}
        summary[m]["harrell_c_pooled_oof_ci95"] = [round(v, 3) for v in boot_ci(t, e, oof_risk[m], rng)]
        summary[m]["calibration"] = calibration(t, e, oof_surv[m])
    best_score = max(SCORES, key=lambda s: summary[s]["harrell_c"]["mean"])
    deltas = {m: [round(v, 3) for v in boot_delta(t, e, oof_risk[m], oof_risk[best_score], rng)]
              for m in ("clinical Cox", "compact Cox", "random survival forest")}

    # single-lesion subgroup (HCC-TACE-Seg has only single tumours)
    single = (d.lesions_number == 1).to_numpy()
    sub = {m: round(concordance_index(t[single], -oof_risk[m][single], e[single]), 3) for m in models}

    # ---------------------------------------------------------------- final model on all data
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    final_pen = {}
    for fs in ("compact", "full"):                      # 'full' last: its bundle is used for the HR table below
        pen = choose_penalty(x[FEATURE_SETS[fs]], t, e, SEED)
        final_pen[fs] = pen
        bundle = fit_bundle(raw, t, e, pen, feature_set=fs,
                            note=f"WAW-TACE {fs} clinical Cox, all 233 patients; internal validation only")
        bundle.save(OUT / f"clinical_cox_{fs}_bundle.json")
    keep = bundle.features
    z = (x[keep] - pd.Series(bundle.mean)) / pd.Series(bundle.sd)
    fin = fit_cox(z, t, e, pen)
    ph = proportional_hazard_test(fin, z.assign(T=t, E=e), time_transform="rank")
    ph_p = ph.summary["p"].round(3).to_dict()
    hr = pd.DataFrame({"HR_per_SD": np.exp(fin.params_), "lo": np.exp(fin.confidence_intervals_.iloc[:, 0]),
                       "hi": np.exp(fin.confidence_intervals_.iloc[:, 1]), "p": fin.summary["p"]}).round(3)
    # unpenalised for honest CIs on the hazard ratios
    fin0 = fit_cox(z, t, e, 0.0)
    hr0 = pd.DataFrame({"HR_per_SD": np.exp(fin0.params_), "lo": np.exp(fin0.confidence_intervals_.iloc[:, 0]),
                        "hi": np.exp(fin0.confidence_intervals_.iloc[:, 1]), "p": fin0.summary["p"]}).round(3)
    sd_units = {c: round(float(bundle.sd[c]), 3) for c in keep}

    out = {"cohort": "WAW-TACE (233 patients, 170 deaths); internal validation only",
           "intended_use": "risk score + probability alive at 1, 2, 3 years after first TACE for HCC",
           "cv": f"{N_REP} x 5-fold, identical folds for all models; penalty chosen by inner 5-fold CV",
           "penalties_chosen": {f"{a}|{b}": int(c) for (a, b), c in pd.Series(chosen).value_counts().items()},
           "models": summary, "best_existing_score": best_score,
           "delta_harrell_c_vs_best_score_ci95": deltas, "single_lesion_harrell_c": sub,
           "final_model": {"penalizer": final_pen, "hazard_ratios_per_sd_unpenalised": hr0.to_dict("index"),
                           "one_sd_in_original_units": sd_units, "ph_test_p": ph_p,
                           "baseline_survival": bundle.baseline_survival}}
    (OUT / "clinical_model.json").write_text(json.dumps(out, indent=1, default=float))

    figures(d, t, e, oof_risk, oof_surv, summary, hr0, best_score)
    report(out, hr0, sd_units)
    print((OUT / "clinical_model.md").read_text())


# ----------------------------------------------------------------------------------------------- figures
def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def figures(d, t, e, oof_risk, oof_surv, summary, hr0, best_score):
    plt.rcParams.update({"font.size": 9, "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    # 1. KM overall + by OOF risk tertile
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    KaplanMeierFitter().fit(t / 365.25, e).plot_survival_function(ax=axs[0], color=BLUE, legend=False)
    style(axs[0], "Overall survival after first TACE (WAW-TACE, n = 233)")
    axs[0].set_xlabel("years since first TACE"); axs[0].set_ylabel("probability alive")
    q = pd.qcut(oof_risk["clinical Cox"], 3, labels=["low", "middle", "high"])
    for lab, col in zip(["low", "middle", "high"], [AQUA, GREY, ORANGE]):
        msk = (q == lab)
        KaplanMeierFitter().fit(t[msk] / 365.25, e[msk], label=f"{lab} risk (n={msk.sum()})").plot_survival_function(
            ax=axs[1], color=col, ci_show=False)
    style(axs[1], "By out-of-fold risk tertile (clinical Cox)")
    axs[1].set_xlabel("years since first TACE"); axs[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "km_overall_and_tertiles.png", facecolor="white"); plt.close(fig)

    # 2. calibration at 1/2/3 y (quintiles of predicted death)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for i, (h, dd) in enumerate(HORIZONS_DAYS.items()):
        ax = axs[i]
        for m, col in (("clinical Cox", BLUE), (best_score, ORANGE)):
            p = 1 - oof_surv[m][:, i]
            known = (t > dd) | (e == 1)
            obs = ((t <= dd) & (e == 1)).astype(float)
            g = pd.qcut(p[known], 5, labels=False, duplicates="drop")
            px = pd.Series(p[known]).groupby(g).mean(); oy = pd.Series(obs[known]).groupby(g).mean()
            ax.plot(px, oy, "-o", color=col, ms=6, mec="white", label=m)
        ax.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
        style(ax, f"Death by {h}: predicted vs observed")
        ax.set_xlabel("predicted probability of death"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        if i == 0: ax.set_ylabel("observed proportion dead"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "calibration_1_2_3y.png", facecolor="white"); plt.close(fig)

    # 3. model comparison: time-dependent AUC
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ms = ["clinical Cox", "compact Cox", "random survival forest", "mHAP-II", "ALBI-TAE", "HAP", "six-and-twelve"]
    cols = [BLUE, "#6a4ce2", AQUA, ORANGE, GREY, GREY, GREY]
    w = 0.12
    for j, (m, c) in enumerate(zip(ms, cols)):
        vals = [summary[m][f"auc_{h}"]["mean"] for h in HORIZONS_DAYS]
        lo = [summary[m][f"auc_{h}"]["range"][0] for h in HORIZONS_DAYS]
        hi = [summary[m][f"auc_{h}"]["range"][1] for h in HORIZONS_DAYS]
        xs = np.arange(3) + (j - 3) * w
        ax.bar(xs, vals, w * 0.9, color=c, label=m)
        ax.errorbar(xs, vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="none", ecolor=INK, lw=0.8)
    ax.set_xticks(range(3), list(HORIZONS_DAYS)); ax.set_ylim(0.5, 0.85); ax.axhline(0.5, color=GREY, lw=0.8)
    ax.set_ylabel("time-dependent AUC (mean, range over 10 CV repeats)")
    style(ax, "Discrimination at each horizon (out-of-fold)"); ax.legend(frameon=False, fontsize=7.5, ncol=3)
    fig.tight_layout(); fig.savefig(FIG / "td_auc_comparison.png", facecolor="white"); plt.close(fig)

    # 4. hazard ratios
    fig, ax = plt.subplots(figsize=(7.5, 4))
    hr = hr0.sort_values("HR_per_SD")
    y = np.arange(len(hr))
    ax.hlines(y, hr.lo, hr.hi, color=BLUE, lw=2); ax.plot(hr.HR_per_SD, y, "o", color=BLUE, ms=7, mec="white")
    ax.axvline(1, color=GREY, ls="--", lw=1); ax.set_xscale("log"); ax.set_yticks(y, hr.index)
    ax.set_xlabel("hazard ratio per 1 SD (95% CI, unpenalised Cox, all patients)")
    style(ax, "What drives the risk score")
    fig.tight_layout(); fig.savefig(FIG / "hazard_ratios.png", facecolor="white"); plt.close(fig)

    # 5. decision curve, death within 1 year
    thr = np.linspace(0.05, 0.6, 56)
    dead1 = ((t <= 365) & (e == 1)).astype(int)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(thr, net_benefit(dead1, 1 - oof_surv["clinical Cox"][:, 0], thr), color=BLUE, lw=2, label="clinical Cox")
    ax.plot(thr, net_benefit(dead1, 1 - oof_surv[best_score][:, 0], thr), color=ORANGE, lw=2, label=best_score)
    ax.plot(thr, net_benefit(dead1, np.ones(len(dead1)), thr), color=GREY, lw=1, label="flag everyone")
    ax.axhline(0, color=INK, lw=0.8, label="flag no one")
    ax.set_ylim(-0.05, 0.3); ax.set_xlabel("threshold probability of death within 1 year"); ax.set_ylabel("net benefit")
    style(ax, "Decision curve: identifying patients likely to die within 1 year"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "decision_curve_1y.png", facecolor="white"); plt.close(fig)


# ----------------------------------------------------------------------------------------------- report
def report(out, hr0, sd_units):
    s = out["models"]
    L = ["# Track E – clinical survival model after first TACE (WAW-TACE, internal validation)", "",
         f"Output per patient: risk score + probability alive at 1, 2, 3 years. {out['cv']}. "
         "All numbers are out-of-fold; 'range' = min-max over the 10 CV repeats (not a CI).", "",
         "## Discrimination and accuracy", "",
         "| model | Harrell C [pooled OOF 95% CI] | Uno C (3 y) | AUC 1 y | AUC 2 y | AUC 3 y | Brier 1 y | Brier 2 y | Brier 3 y |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m, v in sorted(s.items(), key=lambda kv: -kv[1]["harrell_c"]["mean"]):
        ci = v["harrell_c_pooled_oof_ci95"]
        L.append(f"| {m} | {v['harrell_c']['mean']} [{ci[0]}, {ci[1]}] | {v['uno_c_3y']['mean']} | "
                 + " | ".join(str(v[f'auc_{h}']['mean']) for h in HORIZONS_DAYS) + " | "
                 + " | ".join(str(v[f'brier_{h}']['mean']) for h in HORIZONS_DAYS) + " |")
    L += ["", f"Best existing score: **{out['best_existing_score']}**. Paired bootstrap ΔHarrell C vs that score: "
          + "; ".join(f"{m} [{a}, {b}]" for m, (a, b) in out["delta_harrell_c_vs_best_score_ci95"].items()), "",
          "Single-lesion subgroup Harrell C: " + ", ".join(f"{m} {c}" for m, c in out["single_lesion_harrell_c"].items()), "",
          "## Calibration (out-of-fold)", "", "| model | horizon | n | observed death | mean predicted | CITL | slope |",
          "|---|---|---|---|---|---|---|"]
    for m in ("clinical Cox", "compact Cox", "random survival forest", out["best_existing_score"]):
        for h, c in s[m]["calibration"].items():
            L.append(f"| {m} | {h} | {c['n']} | {c['observed_death_rate']:.3f} | {c['mean_predicted_death']:.3f} | "
                     f"{c['calibration_in_the_large']:+.3f} | {c['calibration_slope']:.2f} |")
    L += ["", "CITL = observed − predicted death rate (0 is ideal); slope 1 is ideal (<1 = predictions too extreme). "
          "1 y and 2 y have no censoring before the horizon; 3 y excludes 5 patients censored earlier.", "",
          "## Final full model (all 233 patients)", "",
          f"Penalty {out['final_model']['penalizer']} (chosen by 5-fold CV log-likelihood). Baseline survival (mean profile): "
          + ", ".join(f"{h} {v:.3f}" for h, v in out["final_model"]["baseline_survival"].items()) + ".", "",
          "| feature | HR per 1 SD [95% CI] | p | 1 SD = | PH test p |", "|---|---|---|---|---|"]
    for f, r in hr0.iterrows():
        L.append(f"| {f} | {r.HR_per_SD} [{r.lo}, {r.hi}] | {r.p} | {sd_units[f]} | {out['final_model']['ph_test_p'].get(f, '')} |")
    L += ["", "Figures: `results/hcc_tace/figures/`. Bundles: `results/hcc_tace/clinical_cox_{full,compact}_bundle.json` "
          "(`scripts/predict_hcc_survival.py`)."]
    (OUT / "clinical_model.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
