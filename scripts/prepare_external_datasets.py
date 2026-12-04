"""Download (checksum-verified), build and validate the NAFLD datasets.

    python scripts/prepare_external_datasets.py              # NAFLD datasets only
    python scripts/prepare_external_datasets.py --no-download
    python scripts/prepare_external_datasets.py --audit      # + reproduce the Mendeley provenance audit
                                                             #   (AUL + Mendeley v4 go to a temp folder, deleted after)
Layout
    data/archive_unpaired/raw/<dataset>/                        verified original files (+ olmsted_nafld/nafld.rda, byra/frames/*.png)
    data/archive_unpaired/processed/nafld_cohorts/*.csv         analysis tables (git-ignored; regenerate with this script)
Outputs
    results/external/dataset_validation.json   registry decisions + quality profile + leakage checks (+ audit)
    results/external/provenance_audit_mendeley_vs_aul.csv   (only with --audit)
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.external_data import registry  # noqa: E402
from src.external_data.download import PROCESSED_ROOT, fetch_all, raw_dir, sha256  # noqa: E402
from src.external_data.imaging import build_aul_manifest, export_byra, provenance_audit, _safe_extract  # noqa: E402
from src.external_data.nhanes import build_nhanes3, build_nhanes_lux  # noqa: E402
from src.external_data.olmsted import build_olmsted, load_tables  # noqa: E402
from src.external_data.validate import profile  # noqa: E402
from src.external_data.wuhan import build_wuhan  # noqa: E402

PROCESSED = PROCESSED_ROOT
BYRA_FRAMES = raw_dir("byra") / "frames"
RESULTS = REPO / "results" / "external"
MENDELEY_V3_IMAGES = REPO / "data/archive_unpaired/raw/nafld_ultrasound/NFLD_UltraSound_Image_&_Clinical_Dataset/images"


def nafld_tables():
    tables = {}
    for cycle, key in (("J", "nhanes_2017_2018"), ("L", "nhanes_2021_2023")):
        tables[key] = build_nhanes_lux(raw_dir(key), cycle)
    tables["nhanes3"] = build_nhanes3(raw_dir("nhanes3"), raw_dir("nhanes_mortality") / "NHANES_III_MORT_2019_PUBLIC.dat")
    ol = load_tables(raw_dir("olmsted_nafld") / "survival_3.8-13.tar.gz", raw_dir("olmsted_nafld"))
    tables["olmsted_nafld"] = build_olmsted(ol)
    wu = manual_files_status("wuhan_nafld")
    if wu["status"] == "verified":
        tables["wuhan_nafld"] = build_wuhan(raw_dir("wuhan_nafld"))
    else:
        print("wuhan_nafld skipped:", wu)
    return tables


def manual_files_status(key):
    """Manual (login-gated) datasets: never downloaded here, only checked against the registered SHA-256."""
    ds = registry.get(key)
    files = {f.name: (raw_dir(key) / f.name) for f in ds.files}
    missing = [n for n, p in files.items() if not p.exists()]
    if missing:
        return {"status": "missing", "files": missing, "how": ds.access_note}
    bad = [n for f in ds.files for n in [f.name] if sha256(files[n]) != f.sha256]
    return {"status": "CHECKSUM MISMATCH", "files": bad} if bad else {"status": "verified"}


def quality(tables, byra):
    prof = {}
    for k in ("nhanes_2017_2018", "nhanes_2021_2023"):
        df = tables[k]
        el = df[df.analysis_eligible == 1]
        prof[k] = profile(el, k, "seqn", ["steatosis_s1", "steatosis_s2", "masld", "fibrosis_f2", "fibrosis_f3", "fibrosis_f4"])
        adult = (df.age >= 18) & (df.exam_complete == 1)
        prof[k]["exclusions_adults"] = {
            "adults_with_exam": int(adult.sum()),
            "viral_hepatitis": int((adult & (df.viral_hepatitis == 1)).sum()),
            "excess_alcohol": int((adult & (df.excess_alcohol == 1)).sum()),
            "unreliable_lsm": int((adult & (df.lsm_reliable == 0) & df.lsm.notna()).sum()),
            "alcohol_unknown_in_eligible": int(el.alcohol_g_day.isna().sum()),
        }
        nafld = el[el.steatosis_s1 == 1]
        prof[k]["nafld_subgroup"] = {"n": int(len(nafld)),
                                     "fibrosis_f2_in_nafld": int(nafld.fibrosis_f2.sum()),
                                     "fibrosis_f3_in_nafld": int(nafld.fibrosis_f3.sum())}
    n3 = tables["nhanes3"]
    e3 = n3[n3.analysis_eligible == 1]
    prof["nhanes3"] = profile(e3, "nhanes3", "seqn", ["us_grade", "us_steatosis", "nafld_us", "died", "cvd_death"])
    prof["nhanes3"]["exclusions"] = {"excess_alcohol": int((n3.excess_alcohol == 1).sum()),
                                     "viral_hepatitis": int((n3.viral_hepatitis == 1).sum()),
                                     "alcohol_unknown_in_eligible": int(e3.alcohol_g_day.isna().sum())}
    prof["nhanes3"]["followup_years_median"] = round(float(e3.followup_months.median() / 12), 1)
    o = tables["olmsted_nafld"]
    prof["olmsted_nafld"] = profile(o, "olmsted_nafld", "id", ["case", "death", "e_nafld", "e_diabetes", "e_mi", "e_stroke"])
    prof["olmsted_nafld"]["followup_years_median"] = round(float(o.t_death.median() / 365.25), 1)
    prof["olmsted_nafld"]["incident_nafld_in_controls"] = int(o[o.case == 0].e_nafld.sum())
    bp = byra.drop_duplicates("patient_id")
    if "wuhan_nafld" in tables:
        w = tables["wuhan_nafld"]
        prof["wuhan_nafld"] = profile(w, "wuhan_nafld", "id", ["nafld_us", "alcohol_use", "nafld_strict_eligible"])
        ws = w[w.nafld_strict_eligible == 1]
        prof["wuhan_nafld"]["strict_nafld_non_drinkers"] = {"n": int(len(ws)), "nafld": int(ws.nafld_us.sum())}
        prof["wuhan_nafld"]["author_imputed_cells_reset_to_missing"] = int(w.n_imputed_cells_reset.sum())
        prof["wuhan_nafld"]["dropped_columns"] = {"FIB-4 score": "0 for every non-NAFLD row (label leak)",
                                                  "ASCVD risk score": "derived risk score, not a routine marker"}
    prof["byra"] = {"patients": int(len(bp)), "frames": int(len(byra)),
                    "steatosis_patients": bp.steatosis.value_counts().to_dict(),
                    "fat_percent_range": [int(bp.fat_percent.min()), int(bp.fat_percent.max())],
                    "label_rule_check_fat_ge_5_equals_class": bool(((bp.fat_percent >= 5).astype(int) == bp.steatosis).all())}
    return prof


def provenance(byra, tmp: Path):
    """Reproduce the finding that the Mendeley 'NAFLD' images are copies of AUL focal-mass images.
    AUL and Mendeley v4 are not NAFLD data: they live only in `tmp`, which is deleted afterwards."""
    aul_dir = tmp / "aul" / "extracted"
    aul = build_aul_manifest(raw_dir("aul", tmp), aul_dir)
    v4_dir = tmp / "mendeley_nafld" / "extracted"
    with zipfile.ZipFile(raw_dir("mendeley_nafld", tmp) / "NFLD_UltraSound_Image_&_Clinical_Dataset.zip") as zf:
        _safe_extract(zf, v4_dir)
    audits = []
    for ver, root in (("v1-v3 (repo copy)", MENDELEY_V3_IMAGES), ("v4", next(v4_dir.rglob("images")))):
        a = provenance_audit(sorted(root.glob("*/*.jpg")), aul, aul_dir)
        a.insert(0, "mendeley_version", ver)
        a["same_class"] = a.query_folder.str.lower().str.replace("malignent", "malignant") == a.nearest_class.str.lower()
        audits.append(a)
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(RESULTS / "provenance_audit_mendeley_vs_aul.csv", index=False)
    byra_probe = provenance_audit([BYRA_FRAMES / p for p in byra.path[::10]], aul, aul_dir)
    summary = {v: {"images": int(len(g)), "byte_identical_to_aul": int(g.exact_match.notna().sum()),
                   "near_duplicate_of_aul": int(g.near_duplicate.sum()), "same_class_as_aul": int(g.same_class.sum())}
               for v, g in audit.groupby("mendeley_version")}
    summary["byra_vs_aul_near_duplicates"] = int(byra_probe.near_duplicate.sum())
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--audit", action="store_true", help="also reproduce the Mendeley-vs-AUL provenance audit")
    args = ap.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = {"registry": {k: {"decision": d.decision, "nafld_relevance": d.nafld_relevance, "reason": d.decision_reason,
                               "licence": d.licence, "landing_page": d.landing_page, "audit_only": d.audit_only}
                           for k, d in registry.DATASETS.items()}}

    if not args.no_download:
        dl = fetch_all()
        report["download"] = dl
        failed = [(k, r["file"]) for k, rows in dl.items() for r in rows if r["status"] not in ("present", "downloaded")]
        if failed:
            print("download problems:", failed)

    tables = nafld_tables()
    for k, df in tables.items():
        df.to_csv(PROCESSED / f"{k}.csv", index=False)
    byra = export_byra(raw_dir("byra") / "dataset_liver_bmodes_steatosis_assessment_IJCARS.mat",
                       BYRA_FRAMES)
    byra.to_csv(PROCESSED / "byra_frames.csv", index=False)
    report["quality"] = quality(tables, byra)
    report["manual_datasets"] = {"wuhan_nafld": manual_files_status("wuhan_nafld")}

    j, l = tables["nhanes_2017_2018"], tables["nhanes_2021_2023"]
    report["leakage_checks"] = {
        "nhanes_J_vs_L_shared_seqn": int(len(set(j.seqn) & set(l.seqn))),
        "byra_patients_with_frames_in_one_patient_only": bool(byra.groupby("path").patient_id.nunique().max() == 1),
    }
    if args.audit:
        with tempfile.TemporaryDirectory(prefix="nafld_audit_") as tmp:
            tmp = Path(tmp)
            dl = fetch_all(keys=["aul", "mendeley_nafld"], audit_root=tmp)
            bad = [(k, r["file"], r["status"]) for k, rows in dl.items() for r in rows if r["status"] not in ("present", "downloaded")]
            if bad:
                raise SystemExit(f"audit download failed: {bad}")
            report["provenance_audit"] = provenance(byra, tmp)

    (RESULTS / "dataset_validation.json").write_text(json.dumps(report, indent=2, default=str))
    short = {k: {kk: vv for kk, vv in v.items() if kk in ("rows", "patients", "labels", "nafld_subgroup",
                                                         "exclusions", "followup_years_median")}
             for k, v in report["quality"].items()}
    print(json.dumps({"quality": short, "leakage_checks": report["leakage_checks"],
                      "provenance_audit": report.get("provenance_audit", "skipped (use --audit)")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
