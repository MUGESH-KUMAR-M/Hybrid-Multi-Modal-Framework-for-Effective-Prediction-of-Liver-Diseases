"""Track E: internal validation of the multimodal model (transport Cox + frozen Merlin CT embedding, late fusion)
on WAW-TACE, then freeze it for the single external run. Model definition: src/hcc/fusion.py (pre-specified 2026-12-05).

Compared with identical 10 x 5-fold CV (same folds as every other Track E script):
  transport Cox (clinical + CT-mask diameter) | Merlin-only Cox (5 PCs) | late fusion (transport + Merlin)
E1 (Merlin adds to transport, internal): lower 95 % CI of dC (fusion - transport) > 0.
The frozen bundle is written whatever the result; HCC-TACE-Seg outcomes are not opened here.
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from src.hcc.fusion import CLIN, apply_pca, fit_fusion, fit_pca, predict_fusion, to_json  # noqa: E402
from run_hcc_clinical_model import N_REP, SEED, boot_ci, boot_delta, calibration, choose_penalty, cox_predict, metrics  # noqa: E402
from run_hcc_transport_model import waw_matrix  # noqa: E402

warnings.filterwarnings("ignore")
RAW = REPO / "data/raw/waw_tace/clinical_data_wawtace_v2_15_07_2024.xlsx"
EMB = REPO / "data/processed/hcc_tace/merlin_waw.npz"
OUT = REPO / "results/hcc_tace"


def main():
    d = pd.read_excel(RAW)
    xc = waw_matrix(d)[CLIN].reset_index(drop=True)
    xc = xc.fillna(xc.median())
    z = np.load(EMB)
    pos = {int(i): k for k, i in enumerate(z["ids"])}
    emb = z["emb"][[pos[int(p)] for p in d.PATPRI]]
    t, e, n = d.survival_time.to_numpy(float), d.death.to_numpy(int), len(d)
    models = ["transport Cox", "Merlin-only Cox", "late fusion (transport + Merlin)"]
    per_rep = {m: [] for m in models}; oof_r = {m: np.zeros(n) for m in models}; oof_s = {m: np.zeros((n, 3)) for m in models}
    pens = {"clin": [], "ct": []}
    for r in range(N_REP):
        rr = {m: np.zeros(n) for m in models}; rs = {m: np.zeros((n, 3)) for m in models}
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(xc, e)):
            seed = SEED + 100 * r + k
            p = fit_pca(emb[tr]); ptr, pte = apply_pca(p, emb[tr]), apply_pca(p, emb[te])
            pc = choose_penalty(xc.iloc[tr].reset_index(drop=True), t[tr], e[tr], seed)
            pi = choose_penalty(ptr, t[tr], e[tr], seed)
            pens["clin"].append(pc); pens["ct"].append(pi)
            rr[models[0]][te], rs[models[0]][te] = cox_predict(xc.iloc[tr], t[tr], e[tr], xc.iloc[te], pc)
            rr[models[1]][te], rs[models[1]][te] = cox_predict(ptr, t[tr], e[tr], pte, pi)
            fm = fit_fusion(xc.iloc[tr].reset_index(drop=True), emb[tr], t[tr], e[tr], pc, pi, seed)
            lp, sv, _ = predict_fusion(fm, xc.iloc[te], emb[te])
            rr[models[2]][te], rs[models[2]][te] = lp, sv
        for m in models:
            per_rep[m].append(metrics(t, e, rr[m], rs[m]))
            oof_r[m] += rr[m] / N_REP; oof_s[m] += rs[m] / N_REP
        print(f"repeat {r + 1}/{N_REP}", flush=True)

    rng = np.random.default_rng(SEED)
    summ = {}
    for m in models:
        df = pd.DataFrame(per_rep[m]).drop(columns="ibs_3y")
        summ[m] = {k: round(float(df[k].mean()), 3) for k in df.columns}
        summ[m]["harrell_c_ci95"] = [round(v, 3) for v in boot_ci(t, e, oof_r[m], rng)]
        summ[m]["calibration_slope"] = {h: round(v["calibration_slope"], 2) for h, v in calibration(t, e, oof_s[m]).items()}
    delta = {"fusion vs transport": [round(v, 3) for v in boot_delta(t, e, oof_r[models[2]], oof_r[models[0]], rng)],
             "Merlin-only vs transport": [round(v, 3) for v in boot_delta(t, e, oof_r[models[1]], oof_r[models[0]], rng)]}
    rep = [a["harrell_c"] - b["harrell_c"] for a, b in zip(per_rep[models[2]], per_rep[models[0]])]
    e1 = delta["fusion vs transport"][0] > 0

    pc = choose_penalty(xc, t, e, SEED)
    pi = choose_penalty(apply_pca(fit_pca(emb), emb), t, e, SEED)
    bundle = fit_fusion(xc, emb, t, e, pc, pi, SEED)
    bundle["note"] = ("Track E late fusion, WAW-TACE only, frozen 2026-12-05 before any HCC-TACE-Seg outcome was opened. "
                      "Merlin image encoder, tumour-segmented CT series.")
    bpath = OUT / "merlin_fusion_bundle.json"
    bpath.write_text(to_json(bundle))
    digest = hashlib.sha256(bpath.read_bytes()).hexdigest()
    fb = REPO / "config/frozen_bundles.json"
    frozen = json.loads(fb.read_text()); frozen["merlin_fusion_bundle.json"] = digest
    fb.write_text(json.dumps(frozen, indent=1))

    res = {"n": n, "events": int(e.sum()), "models": summ, "delta_c_ci95": delta,
           "delta_c_per_repeat_fusion_minus_transport": {"mean": round(float(np.mean(rep)), 4),
                                                         "range": [round(min(rep), 4), round(max(rep), 4)]},
           "E1_internal_supported": bool(e1), "penalties_median": {k: float(np.median(v)) for k, v in pens.items()},
           "frozen_bundle_sha256": digest, "stacker_coef_per_sd": bundle["stacker"]["coef"]}
    (OUT / "merlin_fusion.json").write_text(json.dumps(res, indent=1))
    lines = ["# Track E – transport Cox + frozen Merlin CT embedding (WAW-TACE internal, E1)", "",
             f"n = {n}, deaths = {int(e.sum())}. 10 x 5-fold CV, identical folds. Merlin 2,048-d embedding of the "
             "tumour-segmented CT series -> 5 PCs fitted inside each training fold.", "",
             "| model | Harrell C [95 % CI] | Uno C 3 y | AUC 1 y / 2 y / 3 y | cal. slope 1 / 2 / 3 y |", "|---|---|---|---|---|"]
    for m, s in summ.items():
        cs = s["calibration_slope"]
        lines.append(f"| {m} | {s['harrell_c']:.3f} [{s['harrell_c_ci95'][0]:.3f}, {s['harrell_c_ci95'][1]:.3f}] | "
                     f"{s['uno_c_3y']:.3f} | {s['auc_1y']:.3f} / {s['auc_2y']:.3f} / {s['auc_3y']:.3f} | "
                     f"{cs['1y']} / {cs['2y']} / {cs['3y']} |")
    lines += ["", f"- dC fusion - transport: {delta['fusion vs transport']} (per repeat mean {np.mean(rep):+.4f}, "
              f"range [{min(rep):+.4f}, {max(rep):+.4f}])",
              f"- dC Merlin-only - transport: {delta['Merlin-only vs transport']}",
              f"- **E1 (internal, Merlin): {'supported' if e1 else 'not supported'}**",
              f"- Frozen bundle `results/hcc_tace/merlin_fusion_bundle.json`, SHA-256 `{digest}`; stacker coef per SD "
              f"{ {k: round(v, 3) for k, v in bundle['stacker']['coef'].items()} }. HCC-TACE-Seg outcomes not opened."]
    (OUT / "merlin_fusion.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
