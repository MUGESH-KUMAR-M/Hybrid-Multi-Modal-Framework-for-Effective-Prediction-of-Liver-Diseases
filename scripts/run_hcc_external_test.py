"""Track E: THE single external test on HCC-TACE-Seg (MD Anderson), run once after both bundles are frozen.

Pre-specified (plan §4, §11, §12, src/hcc/fusion.py), nothing is tuned on these patients:
  models       transport Cox (frozen)  |  late fusion transport + Merlin (frozen)
  comparators  Child-Pugh class (A/B/C), BCLC (A-D), CLIP score, Okuda stage  (higher = worse; as recorded)
  outcome      overall survival from the table (weeks x 7 = days), death flag
  metrics      Harrell C with 1,000 bootstrap CI; paired bootstrap dC; time-dependent AUC 1 y / 2 y;
               calibration: Cox slope of the frozen linear predictor, predicted vs Kaplan-Meier survival at 1 y / 2 y
  hypotheses   E1 external: fusion beats transport (lower CI of dC > 0)
               E2 external: transport (and fusion) beat the best comparator (lower CI of dC > 0)
               E4: calibration slope 0.8-1.2
Guards: the bundle hashes must equal config/frozen_bundles.json; the first run writes results/hcc_tace/EXTERNAL_OPENED,
and later runs only reproduce the same numbers (they refuse if a bundle changed).
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from src.hcc.fusion import from_json, predict_fusion  # noqa: E402
from src.hcc.tcia import load_tcia_inputs, load_tcia_outcomes  # noqa: E402
from run_hcc_transport_model import transport_features  # noqa: E402

warnings.filterwarnings("ignore")
OUT = REPO / "results/hcc_tace"; PROC = REPO / "data/processed/hcc_tace"
SEED, N_BOOT = 42, 1000
H = {"1y": 365, "2y": 730}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_frozen() -> dict:
    want = json.loads((REPO / "config/frozen_bundles.json").read_text())
    got = {k: sha(OUT / k) for k in want}
    if got != want:
        sys.exit(f"frozen bundle changed: {got} vs {want}")
    return got


def transport_lp(b: dict, x: pd.DataFrame) -> np.ndarray:
    f = b["features"]
    z = (x[f] - pd.Series(b["mean"])[f]) / pd.Series(b["sd"])[f]
    return z.values @ pd.Series(b["coef_per_sd"])[f].values


def transport_surv(b: dict, lp: np.ndarray) -> np.ndarray:
    return np.c_[[b["baseline_survival_at_mean"][h] ** np.exp(lp) for h in H]].T


def cidx(t, e, r):
    return concordance_index(t, -r, e)


def boot(t, e, rs: dict, pairs, rng):
    n = len(t); cs = {k: [] for k in rs}; ds = {p: [] for p in pairs}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        c = {k: cidx(t[i], e[i], r[i]) for k, r in rs.items()}
        for k in rs: cs[k].append(c[k])
        for a, b in pairs: ds[(a, b)].append(c[a] - c[b])
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return {k: q(v) for k, v in cs.items()}, {f"{a} vs {b}": q(v) for (a, b), v in ds.items()}


def main():
    hashes = check_frozen()
    marker = OUT / "EXTERNAL_OPENED"
    first = not marker.exists()

    tin = load_tcia_inputs()
    ct = pd.read_csv(PROC / "tcia_ct_measurements.csv")
    z = np.load(PROC / "merlin_tcia.npz")
    d = tin.merge(ct[["PatientID", "max_axial_diameter_mm"]], left_on="dicom_patient_id", right_on="PatientID")
    pos = {str(i): k for k, i in enumerate(z["ids"])}
    emb = z["emb"][[pos[p] for p in d.dicom_patient_id]]
    x = transport_features(d.child_pugh_bc, d.afp_ng_ml, d.max_axial_diameter_mm, d.multifocal)

    tb = json.loads((OUT / "transport_cox_bundle.json").read_text())
    fb = from_json(OUT / "merlin_fusion_bundle.json")
    lp_t = transport_lp(tb, x); s_t = transport_surv(tb, lp_t)
    lp_f, s_f, branches = predict_fusion(fb, x, emb); s_f = s_f[:, :2]

    # ---- outcomes opened here (once) ----
    o = load_tcia_outcomes(i_have_frozen_the_bundle=True)
    d = d.merge(o, on="dicom_patient_id", how="left")
    if d.survival_time.isna().any():
        sys.exit("outcome missing for some patients")
    t, e = d.survival_time.to_numpy(float), d.death.to_numpy(int)

    comp = {
        "Child-Pugh class": d.cps.map({"A": 0, "B": 1, "C": 2}).astype(float).to_numpy(),
        "BCLC": d.bclc.map({"Stage-A": 0, "Stage-B": 1, "Stage-C": 2, "Stage-D": 3}).astype(float).to_numpy(),
        "CLIP score": d.clip_score.str.extract(r"(\d+)")[0].astype(float).to_numpy(),
        "Okuda": d.okuda.map({"Stage I": 1, "Stage II": 2, "Stage III": 3}).astype(float).to_numpy(),
    }
    risks = {"transport Cox": lp_t, "late fusion (transport + Merlin)": lp_f,
             "Merlin branch alone": branches.risk_ct.to_numpy(), **comp}
    for k, v in risks.items():
        if np.isnan(v).any():
            sys.exit(f"{k}: missing values {int(np.isnan(v).sum())}")
    harrell = {k: round(cidx(t, e, v), 3) for k, v in risks.items()}
    best_comp = max(comp, key=lambda k: harrell[k])
    pairs = [("late fusion (transport + Merlin)", "transport Cox"), ("transport Cox", best_comp),
             ("late fusion (transport + Merlin)", best_comp)]
    rng = np.random.default_rng(SEED)
    ci, dci = boot(t, e, risks, pairs, rng)

    y = Surv.from_arrays(e.astype(bool), t)
    auc = {}
    for k in ("transport Cox", "late fusion (transport + Merlin)", best_comp):
        a, _ = cumulative_dynamic_auc(y, y, risks[k], np.array(list(H.values())))
        auc[k] = [round(float(v), 3) for v in a]

    cal = {}
    km = KaplanMeierFitter().fit(t, e)
    for k, lp, s in (("transport Cox", lp_t, s_t), ("late fusion (transport + Merlin)", lp_f, s_f)):
        slope = float(CoxPHFitter().fit(pd.DataFrame({"lp": lp, "T": t, "E": e}), "T", "E").params_["lp"])
        cal[k] = {"cox_slope": round(slope, 2),
                  **{f"pred_vs_km_{h}": [round(float(s[:, i].mean()), 3), round(float(km.predict(dd)), 3)]
                     for i, (h, dd) in enumerate(H.items())}}

    e1 = dci[pairs[0][0] + " vs " + pairs[0][1]][0] > 0
    e2_t = dci[f"transport Cox vs {best_comp}"][0] > 0
    e2_f = dci[f"late fusion (transport + Merlin) vs {best_comp}"][0] > 0
    res = {"opened_first_time": first, "bundle_sha256": hashes, "n": int(len(d)), "deaths": int(e.sum()),
           "median_follow_up_days_reverse_km": round(float(KaplanMeierFitter().fit(t, 1 - e).median_survival_time_), 0),
           "harrell_c": harrell, "harrell_c_ci95": ci, "delta_c_ci95": dci, "best_comparator": best_comp,
           "time_dependent_auc_1y_2y": auc, "calibration": cal,
           "E1_external_supported": bool(e1), "E2_transport_supported": bool(e2_t), "E2_fusion_supported": bool(e2_f),
           "inputs_outside_training_p1_p99": {c: int(((x[c] < lo) | (x[c] > hi)).sum())
                                              for c, (lo, hi) in tb["training_ranges_p1_p99"].items()}}
    if first:
        marker.write_text(f"HCC-TACE-Seg outcomes first opened {datetime.now().isoformat(timespec='seconds')}\n"
                          + json.dumps(hashes, indent=1) + "\n")
    elif json.loads((OUT / "external_test.json").read_text())["harrell_c"] != harrell:
        sys.exit("re-run gave different numbers from the recorded first run")
    (OUT / "external_test.json").write_text(json.dumps(res, indent=1))

    L = ["# Track E – external test on HCC-TACE-Seg (single run, frozen models)", "",
         f"n = {res['n']}, deaths = {res['deaths']}, median follow-up {res['median_follow_up_days_reverse_km']:.0f} d. "
         f"Bundles: {hashes}.", "",
         "| model / score | Harrell C [95 % CI] |", "|---|---|"]
    L += [f"| {k} | {harrell[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}] |" for k in risks]
    L += ["", "Paired bootstrap dC:", ""] + [f"- {k}: {v}" for k, v in dci.items()]
    L += ["", f"Time-dependent AUC 1 y / 2 y: {auc}", f"Calibration: {cal}",
          f"Inputs outside the WAW-TACE 1-99th percentile range: {res['inputs_outside_training_p1_p99']}", "",
          f"- **E1 external (Merlin fusion beats transport): {'supported' if e1 else 'not supported'}**",
          f"- **E2 external (transport beats best existing score, {best_comp}): {'supported' if e2_t else 'not supported'}**",
          f"- **E2 external (fusion beats {best_comp}): {'supported' if e2_f else 'not supported'}**"]
    (OUT / "external_test.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
