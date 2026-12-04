"""Track E external cohort: HCC-TACE-Seg clinical table (MD Anderson, via NCI Imaging Data Commons v25).

The TCIA web site was unreachable on 2026-12-04; the same clinical table is published by IDC (the NCI mirror of TCIA):
  s3://idc-open-metadata/bigquery_export/idc_v25_clinical/hcc_tace_seg_clinical/000000000000.parquet (105 x 59)
It was split once, before any analysis, into
  hcc_tace_seg_inputs.csv           pre-treatment columns only (used for model inputs and data checks)
  hcc_tace_seg_outcomes_SEALED.csv  survival, progression and post-TACE response (read-only file)
The sealed file is opened by load_tcia_outcomes() only, and only by the single external evaluation run after the
model bundle is frozen and its hash committed (plan §3, rule 3).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CLIN = REPO / "data/raw/hcc_tace_seg/clinical_idc"
INPUTS_CSV = CLIN / "hcc_tace_seg_inputs.csv"
OUTCOMES_CSV = CLIN / "hcc_tace_seg_outcomes_SEALED.csv"
SHA256 = {
    "hcc_tace_seg_clinical_idc_v25.parquet": "d771b9324ac34aa5b2beff1e442683cb2c8bc34d28ea9abcf4d8b159c49db308",
    "hcc_tace_seg_inputs.csv": "eb4671f5aa2532d797ad27625db59148366a4115642f8e98225f3b37f07d5341",
    "hcc_tace_seg_outcomes_SEALED.csv": "7ac17c13813caa6ee2a7ca27a949ae13605636b21ff46d1cf029553a0afbd8c5",
}
# Outcomes and everything measured after the first TACE: never model inputs.
TCIA_FORBIDDEN_AS_INPUT = ["ttp", "censored_0_progressed_1", "os", "death_1_stillaliveorlosttofu_0", "interval_fu"]
TCIA_FORBIDDEN_PREFIXES = ("c_",)          # c_1_easl*, c_*_recist*, c_*_mrecist*: response after TACE cycles


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_files() -> dict:
    return {name: sha256(CLIN / name) == want for name, want in SHA256.items()}


def load_tcia_inputs() -> pd.DataFrame:
    """Pre-treatment inputs, with the transport-model raw variables parsed (same units as WAW-TACE)."""
    if sha256(INPUTS_CSV) != SHA256[INPUTS_CSV.name]:
        raise ValueError("HCC-TACE-Seg inputs file changed: checksum mismatch")
    d = pd.read_csv(INPUTS_CSV, keep_default_na=False, na_values=[""])
    bad = [c for c in d.columns if c in TCIA_FORBIDDEN_AS_INPUT or c.startswith(TCIA_FORBIDDEN_PREFIXES)]
    if bad:
        raise ValueError(f"post-treatment columns in the inputs file: {bad}")
    d["tr_size_cm"] = pd.to_numeric(d.tr_size, errors="coerce")
    d["child_pugh_bc"] = d.cps.map({"A": 0.0, "B": 1.0, "C": 1.0})
    d["multifocal"] = d.tumor_nodul.map({"uninodular": 0.0, "multinodular": 1.0})
    d["afp_ng_ml"] = d.afp.astype(float)
    return d


def load_tcia_outcomes(i_have_frozen_the_bundle: bool = False) -> pd.DataFrame:
    """Overall survival in DAYS (the table gives weeks) + death flag. Guarded: see module docstring."""
    if not i_have_frozen_the_bundle:
        raise PermissionError("HCC-TACE-Seg outcomes are sealed until the model bundle is frozen (plan §3, rule 3)")
    if sha256(OUTCOMES_CSV) != SHA256[OUTCOMES_CSV.name]:
        raise ValueError("HCC-TACE-Seg outcomes file changed: checksum mismatch")
    o = pd.read_csv(OUTCOMES_CSV, keep_default_na=False, na_values=[""])
    return pd.DataFrame({"dicom_patient_id": o.dicom_patient_id, "survival_time": o.os.astype(float) * 7.0,
                         "death": o.death_1_stillaliveorlosttofu_0.astype(int)})


__all__ = ["load_tcia_inputs", "load_tcia_outcomes", "verify_files", "TCIA_FORBIDDEN_AS_INPUT",
           "TCIA_FORBIDDEN_PREFIXES", "SHA256"]
