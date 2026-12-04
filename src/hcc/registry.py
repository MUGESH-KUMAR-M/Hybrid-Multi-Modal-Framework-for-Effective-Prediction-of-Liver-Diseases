"""Track E – prognosis of hepatocellular carcinoma (HCC) after TACE from paired pre-treatment CT + clinical data.

Registry of the paired multimodal datasets. Facts below were checked on 2026-12-03
from the repositories' own APIs (Zenodo record API, TCIA NBIA API) and the data descriptor articles.
Download + verification: scripts/download_hcc_tace.py (Zenodo MD5 per file; TCIA zip test + DICOM count per series).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class HCCDataset:
    key: str
    title: str
    role: str
    patients: int
    content: str
    outcomes: str
    licence: str
    citation: str
    landing_page: str
    local_dir: str                       # symlink in data/raw -> /mnt/e/datasets/...
    notes: List[str] = field(default_factory=list)


DATASETS: Dict[str, HCCDataset] = {
    "waw_tace": HCCDataset(
        key="waw_tace",
        title="WAW-TACE: HCC multiphase CT dataset with segmentations, radiomics features and clinical data",
        role="development (internal cross-validation)",
        patients=233,
        content="multiphase abdominal CT (4 zips, ~47 GB), 377 hand-drawn tumour masks, automated organ masks, "
                "radiomics features, clinical table (45 columns, no missing labs)",
        outcomes="overall survival from first TACE (days; 170 deaths), progression (56 events), first-TACE LR-TR response",
        licence="CC BY 4.0",
        citation="Bartnik K, Bartczak T, Krzyzinski M, et al. WAW-TACE. Zenodo 2024, doi:10.5281/zenodo.12741586",
        landing_page="https://doi.org/10.5281/zenodo.12741586",
        local_dir="data/raw/waw_tace",
        notes=["Etiology: virus 114, alcohol 86, other 33; NASH 0 (not a NAFLD dataset).",
               "Comparator scores supplied: HAP, mHAP-II, ALBI-TAE, six-and-twelve, BCLC (A/B), Child-Pugh."],
    ),
    "hcc_tace_seg": HCCDataset(
        key="hcc_tace_seg",
        title="HCC-TACE-Seg: multimodality annotated HCC dataset with pre- and post-TACE CT (MD Anderson, 2002-2012)",
        role="external test (run once, after the model is frozen)",
        patients=105,
        content="677 series: 572 CT + 105 DICOM-SEG (liver, viable/necrotic tumour, vessels, aorta); "
                "2 studies per patient (pre- and post-TACE); single-tumour patients only; ~28.6 GB",
        outcomes="overall survival and time-to-progression in weeks (clinical table, sealed until the external run)",
        licence="CC BY 4.0 (per TCIA series metadata)",
        citation="Moawad AW, Fuentes D, et al. Sci Data 2023;10:33 (doi:10.1038/s41597-023-01928-3); "
                 "data doi:10.7937/TCIA.5FNA-0924",
        landing_page="https://doi.org/10.7937/TCIA.5FNA-0924",
        local_dir="data/raw/hcc_tace_seg",
        notes=["Only the PRE-procedural study may be used as input; the post-TACE study shows the treatment result.",
               "Clinical table: NCI IDC v25 export (TCIA web site unreachable); see src/hcc/tcia.py.",
               "About half multinodular (53/105); no albumin/bilirubin/INR; tumour size 53/105 -> measured from SEG."],
    ),
}

# Columns of the WAW-TACE clinical table, by role. Post-treatment information must never be a model input.
WAW_INPUTS_CLINICAL = ["age", "gender_woman", "etiology_HCV", "etiology_HBV", "etiology_alcoholic",
                       "etiology_cryptogenic", "etiology_mixed", "lesions_number", "lesion1_diameter",
                       "lesion1_dia_30", "lab_albumin", "lab_creatinine", "lab_bilirubin", "lab_afp", "lab_inr",
                       "lab_alt", "cps", "bclc"]
WAW_COMPARATOR_SCORES = ["hap_score", "mhap_2", "albi_tae", "6_12", "6_12_score", "bclc", "cps"]
WAW_OUTCOMES = {"overall_survival": ("survival_time", "death"), "progression": ("progression_time", "progression")}
WAW_FORBIDDEN_AS_INPUT = [
    "death", "survival_time", "progression", "progression_time",         # outcomes
    "initial_tace_answer", "initial_LR_TR", "if_nonV", "nonv", "time_to_nonv",   # response measured after TACE
    "tace_number",                       # sessions over follow-up: longer survivors get more -> survival leak
    "PATPRI",                            # identifier
]
