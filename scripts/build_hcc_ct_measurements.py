"""Track E: tumour measurements from the CT masks of BOTH cohorts with one implementation (src/hcc/ct_measure.py).

Outputs (data/processed/hcc_tace/, git-ignored) + a validation report (results/hcc_tace/ct_measurements.md):
  waw_ct_measurements.csv    per PATPRI: masked phase, diameter, volumes, components
  tcia_ct_measurements.csv   per PatientID: pre-TACE SEG study date, diameter, volumes, components
Validation (inputs only, no outcomes are read):
  WAW   our diameter vs the supplied pyradiomics Maximum2DDiameterSlice (same mask) and vs the clinical diameter
  TCIA  our diameter vs the spreadsheet tumour size (cm; present for 53/105); the SEG study must be the earlier study
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.hcc.ct_measure import measure_tcia_seg, measure_waw_phase, waw_tumour_masks  # noqa: E402
from src.hcc.tcia import load_tcia_inputs  # noqa: E402

WAW = REPO / "data/raw/waw_tace"; TCIA = REPO / "data/raw/hcc_tace_seg"
PROC = REPO / "data/processed/hcc_tace"; OUT = REPO / "results/hcc_tace"


def waw() -> pd.DataFrame:
    masks = waw_tumour_masks(WAW / "tumor_masks_wawtace_v1_08_05_2024.zip")
    rows = []
    for (pat, phase), members in sorted(masks.items()):
        rows.append({"PATPRI": pat, "phase": phase, **measure_waw_phase(WAW / "tumor_masks_wawtace_v1_08_05_2024.zip", members)})
    df = pd.DataFrame(rows)
    # one row per patient: if several phases were masked, keep the arterial (1), else portal (2), else the first
    df["pref"] = df.phase.map({1: 0, 2: 1}).fillna(2)
    return df.sort_values(["PATPRI", "pref"]).drop_duplicates("PATPRI").drop(columns="pref").reset_index(drop=True)


def tcia() -> pd.DataFrame:
    s = pd.DataFrame(json.loads((TCIA / "series_index.json").read_text()))
    rows = []
    for pid, g in s.groupby("PatientID"):
        seg = g[g.Modality == "SEG"]
        if len(seg) != 1:
            raise ValueError(f"{pid}: {len(seg)} SEG series")
        seg = seg.iloc[0]
        first = g.StudyDate.min()
        m = measure_tcia_seg(TCIA / "series" / f"{seg.SeriesInstanceUID}.zip")
        rows.append({"PatientID": pid, "seg_study_date": seg.StudyDate[:10], "seg_on_first_study": seg.StudyDate == first,
                     "n_studies": g.StudyInstanceUID.nunique(), **m})
    return pd.DataFrame(rows)


def main():
    PROC.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    w = waw(); w.to_csv(PROC / "waw_ct_measurements.csv", index=False)
    t = tcia(); t.to_csv(PROC / "tcia_ct_measurements.csv", index=False)

    rad = pd.read_excel(WAW / "radiomics_data_wawtace_09_05_2024.xlsx")
    r = rad[["PATPRI", "phase", "largest_liver_tumor_shape_Maximum2DDiameterSlice"]].rename(
        columns={"largest_liver_tumor_shape_Maximum2DDiameterSlice": "pyrad_diam"})
    wr = w.merge(r, on=["PATPRI", "phase"], how="left")
    ok = wr.pyrad_diam.fillna(0) > 0
    cl = pd.read_excel(WAW / "clinical_data_wawtace_v2_15_07_2024.xlsx")[["PATPRI", "lesion1_diameter"]]
    wc = w.merge(cl, on="PATPRI")
    ti = load_tcia_inputs().merge(t, left_on="dicom_patient_id", right_on="PatientID")
    tok = ti.tr_size_cm.notna()

    def agree(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        rel = np.abs(a - b) / b
        return {"n": int(len(a)), "spearman": round(float(spearmanr(a, b)[0]), 3),
                "median_ratio": round(float(np.median(a / b)), 3), "median_abs_rel_diff": round(float(np.median(rel)), 3)}

    val = {
        "waw_patients_measured": int(len(w)), "waw_phase_counts": w.phase.value_counts().to_dict(),
        "waw_vs_pyradiomics_same_mask": agree(wr.max_axial_diameter_mm[ok], wr.pyrad_diam[ok]),
        "waw_vs_clinical_diameter": agree(wc.max_axial_diameter_mm, wc.lesion1_diameter),
        "tcia_patients_measured": int(len(t)), "tcia_seg_on_first_study": int(t.seg_on_first_study.sum()),
        "tcia_missing_diameter": int(t.max_axial_diameter_mm.isna().sum()),
        "tcia_vs_sheet_size": agree(ti.max_axial_diameter_mm[tok], 10 * ti.tr_size_cm[tok]),
        "waw_diameter_mm": w.max_axial_diameter_mm.describe().round(1).to_dict(),
        "tcia_diameter_mm": t.max_axial_diameter_mm.describe().round(1).to_dict(),
        "waw_components": w.n_tumour_components.value_counts().sort_index().to_dict(),
        "tcia_components": t.n_tumour_components.value_counts().sort_index().to_dict(),
    }
    (OUT / "ct_measurements.json").write_text(json.dumps(val, indent=1, default=str))
    lines = ["# Track E – tumour measurements from CT masks (one implementation for both cohorts)", "",
             "Inputs only; no outcome column was read. Diameter = largest in-plane Feret diameter of the largest tumour.", ""]
    lines += [f"- **{k}**: {v}" for k, v in val.items()]
    (OUT / "ct_measurements.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
