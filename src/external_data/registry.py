"""Registry of datasets for the NAFLD/MASLD project (re-verified 2026-12-02).

Scope rule: a dataset is INCLUDED only if its labels describe non-alcoholic fatty liver disease
(NAFLD, renamed MASLD in 2023) - i.e. hepatic steatosis without another cause, its fibrosis
progression in that population, or outcomes of people with/without NAFLD - AND it is publicly
obtainable from its original source with a usable licence.

Decisions
    included          downloaded from the original source, SHA-256 recorded, contents opened
    included-manual   verified from the repository's own metadata/API, but the host requires a
                      login/token or an application; download by hand (instructions in access_note)
    unverified        appears relevant but could not be verified; not used until it is
    excluded          not NAFLD data, not genuine, retracted, unavailable, or not patient-level

`audit_only=True` marks excluded datasets whose files are still registered so that the
provenance audit of the original Mendeley images can be reproduced
(`scripts/prepare_external_datasets.py --audit` downloads them to a temporary folder and deletes them afterwards).

Evidence for every decision: docs/Phase2_Dataset_Research.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

NHANES_J = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.xpt"
NHANES_L = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.xpt"
NHANES3 = "https://wwwn.cdc.gov/nchs/data/nhanes3/{path}"
LMF = "https://ftp.cdc.gov/pub/health_statistics/NCHs/datalinkage/linked_mortality/{name}"
NHANES_TERMS = ("Public-use data; NCHS data-use restrictions apply (use for statistical research "
                "only, no attempt to identify participants): https://www.cdc.gov/nchs/data_access/restrictions.htm")


@dataclass(frozen=True)
class RemoteFile:
    name: str                  # local file name under <root>/<key>/raw/
    url: str
    sha256: str
    fallback_urls: tuple = ()


@dataclass(frozen=True)
class Dataset:
    key: str
    title: str
    nafld_relevance: str       # what the labels say about NAFLD (or why they do not)
    role: str                  # how the project uses it
    modality: str
    source: str
    landing_page: str
    licence: str
    citation: str
    decision: str
    decision_reason: str
    files: List[RemoteFile] = field(default_factory=list)
    access_note: Optional[str] = None
    audit_only: bool = False


def _nhanes(cycle_url: str, names: Dict[str, str]) -> List[RemoteFile]:
    return [RemoteFile(f"{n}.xpt", cycle_url.format(name=n), h) for n, h in names.items()]


DATASETS: Dict[str, Dataset] = {}


def _add(d: Dataset) -> None:
    assert d.key not in DATASETS, d.key
    DATASETS[d.key] = d


# =========================================================================== INCLUDED
_add(Dataset(
    key="nhanes_2017_2018",
    title="NHANES 2017-2018 with liver transient elastography (FibroScan CAP + LSM)",
    nafld_relevance="Steatosis by CAP (>=302 dB/m) after excluding excess alcohol and viral hepatitis = "
                    "NAFLD/MASLD; LSM gives fibrosis risk within that population.",
    role="Development set: NAFLD detection and fibrosis triage from routine markers",
    modality="tabular (same 11 markers as the original project + GGT, ALP, albumin, platelets, HbA1c)",
    source="CDC / National Center for Health Statistics",
    landing_page="https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017",
    licence=NHANES_TERMS,
    citation="CDC/NCHS. National Health and Nutrition Examination Survey 2017-2018 data.",
    decision="included",
    decision_reason="Real, nationally sampled adults; standardised elastography protocol; objective labels; "
                    "4,443 eligible adults after exclusions.",
    files=_nhanes(NHANES_J, {
        "DEMO_J": "c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec",
        "BMX_J": "8d675e42d8826ac98714b2c3dd4c5138a5e353fb4424f7eff5e6db4a01ce838a",
        "BIOPRO_J": "5bcd5722c1892883b96a9d7fed0befadabacae313f800fadc0133cd5dd00c4c6",
        "HDL_J": "9f4eb41b89f0c9f3d6262f873e671eeb2f2eb40581a8426b2a3c8fd4fc19439e",
        "TRIGLY_J": "3995696f9686ad84aeb008c655639387adb45df5b6bee953acde6f474fe06ffc",
        "GLU_J": "5b38897d0d7bfbc69dd9ca74ffdaf2f6a9bed5a91d4a7bf46e07f1332cc3379e",
        "TCHOL_J": "0291a6a4f6d82dac8392c8c992b519946824dfeda01647935520cf506ed9f4ab",
        "LUX_J": "e6d79981c74d822b8e619ef47f327b85767a48796d636288278e68e4a46ef848",
        "ALQ_J": "53006d407764ad16491f823d25f2781ba55363aee9cb304d3f5d9450cf25d5c1",
        "HEPC_J": "e6914dab57841c25ca6dc4522759d2fd5c6abde0c7e8ba92964e816d1970f91b",
        "HEPBD_J": "edce210184728cf82f6ffb04e90c4f6dcb4b9fb89a9cf1686c26f6ab03253f50",
        "GHB_J": "35f07094573a0061a03ed609a5a363b34eb1b1c7065d1623b43d72e132a8a654",
        "CBC_J": "00f964098dc91272e415344554cbf1b627ecaeb2eda201518527446a7d81e742",
    }),
))

_add(Dataset(
    key="nhanes_2021_2023",
    title="NHANES August 2021 - August 2023 (same elastography + lab components)",
    nafld_relevance="Same NAFLD/MASLD and fibrosis definitions as 2017-2018.",
    role="Temporal external test set (frozen models evaluated once)",
    modality="tabular",
    source="CDC / National Center for Health Statistics",
    landing_page="https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2021-2023",
    licence=NHANES_TERMS,
    citation="CDC/NCHS. National Health and Nutrition Examination Survey August 2021-August 2023 data.",
    decision="included",
    decision_reason="Different participants (0 shared SEQN) recruited 4-6 years later with the same protocol; "
                    "5,089 eligible adults.",
    files=_nhanes(NHANES_L, {
        "DEMO_L": "ca4374a158b493b8b0163e1388da21d57a18d1b9cecff2aa4e2fa2bec494fe23",
        "BMX_L": "44440c416d9ad709e8b1708a5975378ab4d5b18edc39eb5015c2ae7186500170",
        "BIOPRO_L": "912b345aad6b71d53a3bc299a7f3bb0d5530e9fa5b6e76d2d00103979861a476",
        "HDL_L": "c1bb43df5ca366f470b411c043f4aee7ae6552a7f4bca1178bc87b24fb9a7300",
        "TRIGLY_L": "77679864c33b98d9b6db528f3a0ac0a15ea34bde9731c04d23bc9801277975f4",
        "GLU_L": "70f773ab37e3d8485341f32137e280e05b9279e5fe9b6f0362e4052d8fe9a201",
        "TCHOL_L": "5c3312e555bb0706fd97cbd63fcbc9e78f00bda8d2d149732d9dd368169b25d3",
        "LUX_L": "40e49c5f1b58054e4787cd59cdeb224cd7658784b760274c3449bd4c1eb64c34",
        "ALQ_L": "24debf0555c8253e34cce8d6a2e21766c84b10559e0c979c1a36fb4dd86789d9",
        "HEPC_L": "ccdbbec2d51adc948fc4db9f328721c734ed74eac4b33dbba6ed643870231b83",
        "HEPBD_L": "e2828da40dbca482a784a5aa2971bb7923fe43b4199bf7953290a3fb9ff01982",
        "GHB_L": "67aee0353160e2392dc0a33bece99b90764a630c76d82415ac4639105ad9dd03",
        "CBC_L": "4405da2a5899dcd11e3ef4dbec0b4d2fca6d736a3efa7a85afee668baa95923f",
    }),
))

_add(Dataset(
    key="nhanes3",
    title="NHANES III (1988-1994): Hepatic Steatosis ultrasound re-read (HGUHS) + labs + exam",
    nafld_relevance="Ultrasound steatosis graded by trained readers (normal/mild/moderate/severe); with "
                    "excess alcohol (MAPE1-4) and HBsAg/HCV-antibody positives excluded = classical NAFLD.",
    role="Long-term outcome analysis (NAFLD and FIB-4 vs death over ~27 years); graded ultrasound "
         "features double as concept labels",
    modality="tabular (radiologist-trained ultrasound gradings; no images)",
    source="CDC / National Center for Health Statistics",
    landing_page="https://wwwn.cdc.gov/Nchs/data/nhanes3/34a/HGUHS.htm",
    licence=NHANES_TERMS,
    citation="CDC/NCHS. NHANES III Hepatic/Gallbladder Ultrasound and Hepatic Steatosis (HGUHS), "
             "1988-1994 (images re-read 2009-2010).",
    decision="included",
    decision_reason="Only public NAFLD cohort with decades of linked outcomes; 12,587 eligible adults "
                    "after alcohol/viral exclusions.",
    files=[
        RemoteFile("HGUHS.xpt", NHANES3.format(path="34a/HGUHS.xpt"), "829253919e3d5f0760f57f247a8968d8c8ae5f261a4a7c073ca8c1d4b79fa3ff"),
        RemoteFile("lab.dat", NHANES3.format(path="1a/lab.dat"), "b87ae166c02e4907b08b7a52a1c01122b4173ec2970b891b624f43cedc038e48"),
        RemoteFile("lab.sas", NHANES3.format(path="1a/lab.sas"), "fe804748e3881bb8f2a92c57af816d603bdd02e1587f835547cbfc4f82ab8304"),
        RemoteFile("exam.dat", NHANES3.format(path="1a/exam.dat"), "b2eba81d3c4f921a4fafe6847818e27813eab4a3494bcc26f90a6fe3fcc71fec"),
        RemoteFile("exam.sas", NHANES3.format(path="1a/exam.sas"), "240d4c917c3f437063240dbb038184d8e34e2834c5d2596a3ca389ef6ccb3fe6"),
    ],
))

_add(Dataset(
    key="nhanes_mortality",
    title="NCHS 2019 public-use Linked Mortality File for NHANES III",
    nafld_relevance="Outcome labels (death, cause group, months of follow-up to 31 Dec 2019) for the NHANES III NAFLD cohort.",
    role="Outcomes for nhanes3",
    modality="tabular, linked by SEQN",
    source="CDC / NCHS Data Linkage Program",
    landing_page="https://www.cdc.gov/nchs/linked-data/mortality-files/index.html",
    licence=NHANES_TERMS + " Public-use LMF values are perturbed for confidentiality.",
    citation="NCHS. 2019 Public-Use Linked Mortality Files.",
    decision="included",
    decision_reason="Required outcome file for nhanes3.",
    files=[RemoteFile("NHANES_III_MORT_2019_PUBLIC.dat", LMF.format(name="NHANES_III_MORT_2019_PUBLIC.dat"),
                      "224293447dbb8ec9412acf05441ab7d271124a17419dba6cf236ae36d5dd5b98")],
))

_add(Dataset(
    key="olmsted_nafld",
    title="Olmsted County NAFLD community cohort (R package `survival`: nafld1/nafld2/nafld3)",
    nafld_relevance="All adults with a NAFLD diagnosis 1997-2014 + up to 4 age/sex-matched controls, followed "
                    "for incident NAFLD (controls), diabetes, cardiovascular events and death.",
    role="Longitudinal risk: NAFLD as a risk factor; 5-year risk of a new NAFLD diagnosis",
    modality="tabular, longitudinal",
    source="CRAN package `survival` (Therneau); data from Allen et al., Hepatology 2018",
    landing_page="https://cran.r-project.org/package=survival",
    licence="LGPL (>= 2), the licence of the package that distributes the data",
    citation="Allen AM, Therneau TM, Larson JJ, Coward A, Somers VK, Kamath PS. Nonalcoholic fatty liver disease "
             "incidence and impact on metabolic burden and death: a 20 year-community study. Hepatology 2018;67:1726-1736.",
    decision="included",
    decision_reason="Only verified public NAFLD cohort with dated events (17,549 people, up to 19.9 years). "
                    "Known source defect: chol = hdl and dbp = sbp in nafld2 (handled in olmsted.py).",
    files=[RemoteFile(
        "survival_3.8-13.tar.gz", "https://cran.r-project.org/src/contrib/survival_3.8-13.tar.gz",
        "c3a3781103abd8296bea42a7295852f2f4a5a1e10819ca5096ed01797ad040de",
        fallback_urls=("https://cran.r-project.org/src/contrib/Archive/survival/survival_3.8-13.tar.gz",),
    )],
))

_add(Dataset(
    key="byra",
    title="Dataset of B-mode fatty liver ultrasound images (Byra et al.)",
    nafld_relevance="55 severely obese bariatric-surgery patients (BMI 45.9 +/- 5.6); wedge-biopsy steatosis "
                    "(>5% hepatocytes) in 38. Steatosis is metabolic by population; alcohol exclusion is not "
                    "documented on the record, so call it 'steatosis in severe obesity (MASLD population)'.",
    role="Image branch: steatosis detection from B-mode ultrasound (patient-grouped CV)",
    modality="B-mode ultrasound, 10 frames per patient (434 x 636)",
    source="Zenodo",
    landing_page="https://zenodo.org/records/1009146",
    licence="CC BY 4.0",
    citation="Byra M, Styczynski G, Szmigielski C, et al. Transfer learning with deep convolutional neural network "
             "for liver steatosis assessment in ultrasound images. Int J CARS 2018;13(12):1895-1903, "
             "doi:10.1007/s11548-018-1843-2.",
    decision="included",
    decision_reason="Only openly downloadable NAFLD-population ultrasound set with a histological reference.",
    files=[RemoteFile(
        "dataset_liver_bmodes_steatosis_assessment_IJCARS.mat",
        "https://zenodo.org/api/records/1009146/files/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat/content",
        "912dc5367e06ccf24d8ba33e503d7b755b92ba84a6840cb232c92096dbe936f7",
    )],
))

# =========================================================================== INCLUDED - MANUAL
_add(Dataset(
    key="wuhan_nafld",
    title="Fat-to-muscle ratio and NAFLD: single-centre retrospective study (Wuhan Union Hospital)",
    nafld_relevance="1,592 health-check adults aged >= 40; fatty liver by ultrasonography. Alcohol use is yes/no "
                    "only (33 % yes, incl. 357 labelled NAFLD), so strict NAFLD = non-drinkers (n = 1,072).",
    role="Second external test (China) for marker-based NAFLD detection; no images, no FibroScan",
    modality="tabular (one xlsx, 24 columns)",
    source="Dryad, doi:10.5061/dryad.7d7wm3809 (deposit dated 2023-09-29); primary article BMJ Open, "
           "doi:10.1136/bmjopen-2023-072489",
    landing_page="https://doi.org/10.5061/dryad.7d7wm3809",
    licence="CC0 1.0",
    citation="Yan F, Nie G, Zhou N, Zhang M, Peng W. Dryad 2023, doi:10.5061/dryad.7d7wm3809.",
    decision="included-manual",
    decision_reason="Downloaded by hand 2026-12-02; both files match the SHA-256 published by the Dryad API. "
                    "Opened: 1,592 rows, 0 missing cells, 0 duplicate rows. Problems handled in wuhan.py: FIB-4 "
                    "column is 0 for every non-NAFLD row (label leak, dropped); age only in 10-year bands; "
                    "author mean-imputed cells detected by precision and reset to missing; binary alcohol use.",
    files=[
        RemoteFile("Association_of_fat-to-muscle_ratio_with_non-alcoholic_fatty_liver_disease_a_single-centre_"
                   "retrospective_study_1.xlsx", "https://doi.org/10.5061/dryad.7d7wm3809",
                   "ee29e3d0618a1fe7cdf8526084bbe697feee0d4e67aa08ccaf997cb7a006d50c"),
        RemoteFile("README.md", "https://doi.org/10.5061/dryad.7d7wm3809",
                   "85549c8cd53b628672501c00c7ecdcf85a317122be8a85eea2f8f5f5c517b848"),
    ],
    access_note="Dryad file downloads need a login (API bearer token). Download the dataset zip from the landing "
                "page, unzip both files into data/archive_unpaired/raw/wuhan_nafld/ unchanged; prepare_external_datasets.py "
                "checks their SHA-256.",
))

_add(Dataset(
    key="saudi_nafld",
    title="Large annotated ultrasound dataset of NAFLD from Saudi hospitals (KSUMC + NGHA)",
    nafld_relevance="384 patients, 10,352 images (PNG 768x1024); biopsy NAS steatosis grade 0-3 and fibrosis stage 0-4.",
    role="Optional held-out image test for Track C ONLY (no patient IDs -> no patient-grouped CV; never train on it)",
    modality="ultrasound images only",
    source="Data in Brief 2025 (doi:10.1016/j.dib.2024.111266, PMC11774810); data on OSF (doi:10.17605/OSF.IO/C2YG8)",
    landing_page="https://doi.org/10.1016/j.dib.2024.111266",
    licence="Restricted: signed user agreement, non-commercial research (article itself is CC BY-NC)",
    citation="Alshagathrh FM, Househ M, et al. Data in Brief 2025.",
    decision="included-manual",
    decision_reason="Article read 2026-12-02: images in class folders only; 'no specific metadata file containing patient "
                    "information, such as patient ID ... is provided'. So NO blood tests (not paired with markers) and no "
                    "patient grouping (image-level splits would leak). Site patient counts are not fully reconciled in the article.",
    access_note="Request through the OSF project (doi:10.17605/OSF.IO/C2YG8) and sign the user agreement.",
))

_add(Dataset(
    key="pgimer_flfib",
    title="PGIMER Chandigarh FibroScan-labelled MASLD ultrasound dataset (RXL-FLFib)",
    nafld_relevance="Indian MASLD patients: DS1 111 patients / 1,131 B-mode images + DS4 23 / 155 (temporal), labelled "
                    "by FibroScan (steatosis S0-1 vs S2-3, fibrosis F0-1 vs F2-4). Blood tests not described in the abstract.",
    role="Optional image external test for Track C (Indian population); paired fusion only if the release includes labs",
    modality="ultrasound images (+ FibroScan labels; clinical table unconfirmed)",
    source="Bose K, ..., Gupta P, Duseja A. Abdominal Radiology 2025, doi:10.1007/s00261-025-05309-9 (PMID 41284028); "
           "code https://github.com/RadioX-Labs/RXL-FLFib",
    landing_page="https://github.com/RadioX-Labs/RXL-FLFib",
    licence="not stated (repository has no licence; data by request)",
    citation="Bose K et al. Abdom Radiol 2025;51(6):2906-2918.",
    decision="included-manual",
    decision_reason="Paper and repo verified 2026-12-02. Data are released only on request (Google Form linked from the "
                    "README); an open GitHub issue (#4, 2026-10-31) shows another researcher waiting for access. The "
                    "'224 patients / 2,644 images' figure quoted online includes 113 BEHSOF patients - only DS1+DS4 are new.",
    access_note="Request via the form linked in the RXL-FLFib README (https://forms.gle/7CzZYTJKSZgNjWibA); ask explicitly "
                "whether per-patient labs (ALT, AST, platelets, lipids, glucose) and CAP/LSM values are included.",
))


# =========================================================================== UNVERIFIED
_add(Dataset(
    key="behsof",
    title="BEHSOF: Advanced NAFLD dataset with clinical metadata and ultrasound images (Iran, Behbood clinic + Taleghani hospital)",
    nafld_relevance="113 patients, ~1,669 B-mode images, with a per-patient table (Demo_data.csv, 62 columns: age, sex, "
                    "BMI, waist, fasting glucose, labs, insulin, CRP, CAP, E (LSM), FibroScan S/F, steatosis stage). "
                    "The ONLY candidate where ultrasound images + blood tests + FibroScan come from the same patients.",
    role="Would validate true image + marker fusion (plan gate G-data)",
    modality="ultrasound images + tabular (paired)",
    source="Figshare item 26389069 (Zamanian H, Shalbaf A, Sadeghi A, Zali MR, Salehnia M, Dehghan; 2024); "
           "used in Abdominal Radiology 2025, doi:10.1007/s00261-025-05309-9",
    landing_page="https://doi.org/10.6084/m9.figshare.26389069",
    licence="unknown - must be read on the Figshare page",
    citation="Zamanian H, Shalbaf A, et al. BEHSOF. Figshare 2024, doi:10.6084/m9.figshare.26389069.",
    decision="excluded",
    decision_reason="2026-12-02: Figshare record now returns HTTP 410 'Page Removed - the content did not adhere to "
                    "figshare's terms and conditions' (checked in a browser). Removed by the repository for a terms "
                    "violation, so consent/licence cannot be established. Earlier red flag: repeated identical "
                    "height/weight/BMI/waist and insulin values (possible default-filled cells). Not used. The Kaggle "
                    "mirror (mahendarbyra/behsof-dataset, 345 MB) holds only NAFLD/Non-NAFLD jpg folders - no clinical "
                    "table, no patient IDs - and redistributes withdrawn data, so it is not used either.",
    access_note="Withdrawn. Only route: written permission + data-use terms directly from the authors.",
))

# =========================================================================== EXCLUDED
_add(Dataset(
    key="mendeley_nafld", title="Mendeley 'NAFLD Severity Classification with Ultrasound Liver Image & Clinical Data' (6rg4hk6728, v1-v4)",
    nafld_relevance="Claims NAFLD severity, but all 87 images are byte-identical AUL focal-mass images and the "
                    "image-patient pairing changed between versions; the clinical table has no documented origin.",
    role="Legacy demo input and subject of the provenance audit only; excluded from all evidence",
    modality="87 images + 87-row table", source="Mendeley Data", landing_page="https://data.mendeley.com/datasets/6rg4hk6728/4",
    licence="CC BY 4.0", citation="Hoque M, Saha G, et al. Mendeley Data, doi:10.17632/6rg4hk6728.4",
    decision="excluded",
    decision_reason="Not valid NAFLD data (see provenance audit). The repo copy stays in data/archive_unpaired/raw/nafld_ultrasound "
                    "because the existing notebook, API and UI depend on it; it must not be cited as evidence.",
    files=[RemoteFile("NFLD_UltraSound_Image_&_Clinical_Dataset.zip",
                      "https://data.mendeley.com/public-files/datasets/6rg4hk6728/files/06c3af47-8e47-4b0f-b47e-e0901aa3327b/file_downloaded",
                      "fa0cec2d3737473353afb80ee9b83f7e4189ff525d3a31e8207f690fb63bb32f")],
    audit_only=True,
))
_add(Dataset(
    key="aul", title="Annotated Ultrasound Liver images (AUL), Zenodo 7272660",
    nafld_relevance="Focal liver masses (normal / benign mass / malignant mass) - a different disease.",
    role="Reference set for the provenance audit only", modality="735 B-mode images", source="Zenodo",
    landing_page="https://zenodo.org/records/7272660", licence="CC BY 4.0",
    citation="Xu Y, Zheng B, et al. doi:10.5281/zenodo.7272660",
    decision="excluded", decision_reason="Not NAFLD. Source of all Mendeley images.",
    files=[
        RemoteFile("Normal.zip", "https://zenodo.org/api/records/7272660/files/Normal.zip/content",
                   "2eb16a965a30feed102412e3e73e54002ae22e352f439744108b2c9df94b7b16"),
        RemoteFile("Benign.zip", "https://zenodo.org/api/records/7272660/files/Benign.zip/content",
                   "8f07a4d9f4c90e6cb7e080579822e36d8f60b5bafd3faa19a2cb98a1ef6e0d62"),
        RemoteFile("Malignant.zip", "https://zenodo.org/api/records/7272660/files/Malignant.zip/content",
                   "2c1491d61f3e8f71ec60c4aa406ad5321d1915165a1ad8a64867987751d021f7"),
    ],
    audit_only=True,
))


def _excluded(key, title, url, reason):
    _add(Dataset(key=key, title=title, nafld_relevance="-", role="-", modality="-", source="-",
                 landing_page=url, licence="-", citation="-", decision="excluded", decision_reason=reason))


_excluded("ilpd", "UCI Indian Liver Patient Dataset (ILPD)", "https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset",
          "Label is 'liver patient vs not' with unspecified, mixed aetiologies - not NAFLD. Archived (was A3 pretraining, no benefit).")
_excluded("mayo_pbc", "Mayo Clinic 'cirrhosis' dataset (repo data/raw/Cirrhosis)", "https://cran.r-project.org/package=survival",
          "Primary biliary cholangitis trial - a different disease. Archived.")
_excluded("cirrmri600", "CirrMRI600+", "https://doi.org/10.1038/s41597-024-03597-1",
          "Cirrhosis MRI: wrong disease focus and modality. Archived. (DOI from the dataset's LICENSE.txt citation; not re-opened.)")
_excluded("nhanes_mortality_2017_2018", "NCHS LMF for NHANES 2017-2018",
          "https://www.cdc.gov/nchs/linked-data/mortality-files/index.html",
          "NAFLD-relevant but follow-up ends 31 Dec 2019 (<= 2.5 years): too short for risk modelling. Archived.")
_excluded("nagala", "NAGALA cohort (Dryad doi:10.5061/dryad.8q0p192)", "https://doi.org/10.5061/dryad.8q0p192",
          "RETRACTED on Dryad at the authors' request: consent limits use to the original research purpose. "
          "Do not use any copy (many papers and mirrors still circulate it).")
_excluded("wenzhou", "Wenzhou non-obese NAFLD cohort (Dryad doi:10.5061/dryad.1n6c4)", "https://doi.org/10.5061/dryad.1n6c4",
          "DOI registered (CC0, 2016) but the Dryad landing page returns 404 and the API says the identifier "
          "cannot be viewed (2026-12-02): not available.")
_excluded("ukb_sleep_nafld", "NAFLD, sleep behaviors and incident T2D (Dryad doi:10.5061/dryad.cfxpnvx5s)",
          "https://doi.org/10.5061/dryad.cfxpnvx5s",
          "Built on UK Biobank (individual data need a UKB application); NAFLD defined by FLI only; 45 KB deposit is not the cohort.")
_excluded("elastography_meta", "pSWE vs TE meta-analysis (Dryad doi:10.5061/dryad.b7fs1j3)", "https://doi.org/10.5061/dryad.b7fs1j3",
          "Study-level 2x2 tables, not patient-level data.")
_excluded("ad_magnet", "AD-MAGNet Liver Ultrasound Dataset (Mendeley 74pp4d9jfg)", "https://data.mendeley.com/datasets/74pp4d9jfg/1",
          "Not genuine: only the 735 AUL images (uncredited), 0 of 18,000 catalogued files exist, relabelled public tables.")
_excluded("zenodo_19407255", "Zenodo 19407255 'Influence of BMI on the accuracy of liver ultrasound diagnostics'",
          "https://zenodo.org/records/19407255",
          "Labelled 'Dataset' on Zenodo but contains only a 4-page article PDF (191-194.pdf); no images, no patient data.")
_excluded("zenodo_22686712", "Zenodo 22686712 'Diagnostic value of ultrasound signs of liver steatosis in NAFLD'",
          "https://zenodo.org/records/22686712",
          "Labelled 'Dataset' on Zenodo but contains only a 3-page article PDF (88-90.pdf); no images, no patient data.")
_excluded("smc_lud", "SMC-LUD HCC vs haemangioma (Figshare 31112716)", "https://doi.org/10.6084/m9.figshare.31112716",
          "Focal liver lesions - not NAFLD.")
_excluded("tcia_ceus", "TCIA B-mode-and-CEUS-Liver", "https://doi.org/10.7937/TCIA.2021.v4z7-tc39",
          "Focal liver lesions (CEUS trials) - not NAFLD.")
_excluded("stedib", "STEDIB T2D liver-score + multiparametric US dataset (Zenodo 22097482)",
          "https://doi.org/10.5281/zenodo.22097482",
          "Checked 2026-12-02: 40 T2D adults, same-patient blood scores + 2D-SWE/SWD/ATI numbers (no images); "
          "files are access-restricted (request on Zenodo). Too small and no images - not usable for image+lab fusion.")
_excluded("waw_tace", "WAW-TACE HCC multiphase CT + clinical (Zenodo 12741586, CC BY 4.0)",
          "https://doi.org/10.5281/zenodo.12741586",
          "Checked 2026-12-03: 233 HCC patients treated with TACE; multiphase CT (~48 GB) + labs (albumin, bilirubin, "
          "INR, creatinine, ALT, AFP). Paired CT + labs, but liver CANCER, and etiology_NASH = 0 for all 233 "
          "(virus 114, alcohol 86, other 33). Excluded from the NAFLD tracks; used instead for Track E "
          "(HCC prognosis after TACE) - see src/hcc/registry.py.")
_excluded("focus_7d", "FOCUS-7D multi-organ ultrasound (Figshare 31338496)", "https://doi.org/10.6084/m9.figshare.31338496",
          "Checked 2026-12-02: images only (7 organs, segmentation/classification), no blood tests - not paired.")


def get(key: str) -> Dataset:
    return DATASETS[key]


def by_decision(*decisions: str) -> List[Dataset]:
    return [d for d in DATASETS.values() if d.decision in decisions]


def downloadable(keys: Optional[List[str]] = None, audit: bool = False) -> List[Dataset]:
    """Included datasets with scriptable files (plus the audit-only references when audit=True)."""
    out = [d for d in DATASETS.values() if d.files and (d.decision == "included" or (audit and d.audit_only))]
    return [d for d in out if keys is None or d.key in keys]
