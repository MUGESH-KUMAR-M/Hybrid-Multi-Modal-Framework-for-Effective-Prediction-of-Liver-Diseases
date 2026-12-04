"""Predict overall survival after the first TACE for a patient with hepatocellular carcinoma (HCC).

Output: a risk score (higher = shorter expected survival), its percentile in the development cohort, and the
probability of being alive 1, 2 and 3 years after the first TACE.

Not a diagnosis, not for other liver conditions or other HCC treatments. Research use; internally validated on
WAW-TACE only (external validation on HCC-TACE-Seg pending).

    python scripts/predict_hcc_survival.py --json '{"age": 66, "female": 0, "etiology": "viral", "lesions_number": 1,
        "largest_diameter_mm": 45, "albumin_g_dl": 4.0, "bilirubin_mg_dl": 0.8, "afp_ng_ml": 15, "inr": 1.1,
        "creatinine_mg_dl": 0.9, "alt_iu_l": 43}'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.hcc.clinical_model import RAW_INPUTS, CoxBundle, predict  # noqa: E402

BUNDLES = {"compact": REPO / "results/hcc_tace/clinical_cox_compact_bundle.json",
           "full": REPO / "results/hcc_tace/clinical_cox_full_bundle.json"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", help="patient as a JSON string")
    src.add_argument("--file", type=Path, help="patient JSON file")
    ap.add_argument("--model", choices=list(BUNDLES), default="compact")
    a = ap.parse_args()
    patient = json.loads(a.json) if a.json else json.loads(a.file.read_text())
    bundle = CoxBundle.load(BUNDLES[a.model])
    try:
        result = predict(bundle, patient)
    except ValueError as e:
        sys.exit(f"error: {e}\nrequired inputs: " + json.dumps(RAW_INPUTS, indent=1))
    result["model"] = a.model
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
