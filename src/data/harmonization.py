"""
Multimodal data pairing and cross-dataset tabular vocabulary harmonization.

Integrated from HepatoFusion (`notebooks/hepatofusion_main.ipynb`):
    - `prepare_nafld_pairs`: pairs Clinical_data with ultrasound image files using
      exact ID boundary regexes (`id1` never matches `id10`), detects folder-vs-clinical
      label disagreements (e.g., id40, id60), and supports manual overrides.
    - `harmonize` / `build_harmonized_data`: aligns NAFLD (linked), ILPD (external),
      and Cirrhosis (external) onto a shared canonical vocabulary while preserving NaNs
      for unobserved markers (masked in FT-Transformer attention rather than imputed).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

F2L: Dict[str, int] = {"normal": 0, "benign": 1, "malignant": 2}
IMG_EXT: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

CANON = [
    "age",
    "sex",
    "bmi",
    "alt",
    "ast",
    "alp",
    "ggt",
    "bilirubin",
    "albumin",
    "platelets",
    "inr",
    "glucose",
]

ALIGN: Dict[str, Dict[str, Any]] = {
    "ilpd": {
        "rename": {
            "Age": "age",
            "Gender": "sex",
            "Total_Bilirubin": "bilirubin",
            "Alkaline_Phosphotase": "alp",
            "Alamine_Aminotransferase": "alt",
            "Aspartate_Aminotransferase": "ast",
            "Albumin": "albumin",
        },
        "label": "Dataset",
        "label_offset": 1,
        "age_days": False,
    },
    "cirrhosis": {
        "rename": {
            "Age": "age",
            "Sex": "sex",
            "Bilirubin": "bilirubin",
            "Albumin": "albumin",
            "Alk_Phos": "alp",
            "SGOT": "ast",
            "Platelets": "platelets",
            "Prothrombin": "prothrombin_time",
            "Cholesterol": "cholesterol",
            "Tryglicerides": "triglycerides",
        },
        "label": "Stage",
        "label_offset": 1,
        "age_days": True,
    },
}


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def encode_sex(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        return s.astype(str).str.strip().str.lower().str[0].map({"m": 1.0, "f": 0.0})
    return to_num(s).astype(float)


def harmonize(df: pd.DataFrame, rename: Dict[str, str], age_days: bool = False) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for src, dst in rename.items():
        if src not in df.columns:
            continue
        out[dst] = encode_sex(df[src]) if dst == "sex" else to_num(df[src])
    if age_days and "age" in out and out["age"].mean() > 200:
        out["age"] = out["age"] / 365.25
    return out


def prepare_nafld_pairs(
    root: str | Path,
    out_csv: str | Path,
    manual: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Pair NAFLD clinical table with ultrasound images using strict boundary matching."""
    manual = manual or {}
    root = str(root)
    files = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs]
    clin = sorted(
        [f for f in files if os.path.basename(f).lower() in ("clinical_data.csv", "clinical_data.xlsx")],
        key=lambda f: not f.lower().endswith(".csv"),
    )
    if not clin:
        raise FileNotFoundError(f"No Clinical_data.csv/xlsx found under {root}")

    df = pd.read_csv(clin[0]) if clin[0].lower().endswith(".csv") else pd.read_excel(clin[0])
    df.columns = [c.strip() for c in df.columns]

    grade_col = next(c for c in df.columns if c.startswith("Liver Grade"))
    sex_col = next(c for c in df.columns if c.startswith("Gender"))
    out = pd.DataFrame(
        {
            "patient_id": df["ID"].astype(str).str.strip(),
            "age": df["Age"],
            "sex": df[sex_col] - 1,
            "bmi": df["BMI"],
            "waist_cm": df["Waist_cm"],
            "alt": df["ALT"],
            "ast": df["AST"],
            "glucose": df["Glucose"],
            "cholesterol": df["Cholesterol"],
            "ldl": df["LDL"],
            "hdl": df["HDL"],
            "triglycerides": df["Triglycerides"],
            "stage": df[grade_col].astype(int),
        }
    )
    if not out.patient_id.is_unique:
        raise AssertionError("Duplicate patient ids in the clinical table")

    imgs = sorted(
        os.path.relpath(f, root).replace(os.sep, "/")
        for f in files
        if f.lower().endswith(IMG_EXT)
    )

    def rx_id(pid: str):
        return re.compile(rf"(?<![A-Za-z0-9]){re.escape(pid)}(?!\d)", re.I)

    def rx_num(pid: str):
        n = re.sub(r"\D", "", pid)
        return re.compile(rf"(?<!\d)0*{int(n)}(?!\d)") if n else None

    best = None
    for nm, mk in [("ID in path", rx_id), ("number in path", rx_num)]:
        m = {
            pid: ([p for p in imgs if mk(pid).search(os.path.splitext(p)[0])] if mk(pid) else [])
            for pid in out.patient_id
        }
        cov = sum(len(v) > 0 for v in m.values())
        if best is None or cov > best[1]:
            best = (nm, cov, m)

    matches = best[2]
    for pid, p in manual.items():
        if p not in imgs or pid not in matches:
            raise AssertionError(f"Bad manual override {pid}: {p}")
        matches[pid] = [p]

    missing = [p for p, v in matches.items() if not v]
    dups = {p: v for p, v in matches.items() if len(v) > 1 and p not in manual}
    unclaimed = sorted(set(imgs) - {q for v in matches.values() for q in v})

    grade = out.set_index("patient_id").stage
    resolved: Dict[str, str] = {}
    if len(missing) == 1 and len(dups) == 1 and not unclaimed:
        b = missing[0]
        a, cands = next(iter(dups.items()))
        if len(cands) != 2:
            raise AssertionError(f"Expected 2 candidates for {a}, got {len(cands)}")
        fl = [F2L.get(c.split("/")[-2].lower(), -1) for c in cands]
        s01 = int(fl[0] == grade[a]) + int(fl[1] == grade[b])
        s10 = int(fl[1] == grade[a]) + int(fl[0] == grade[b])
        if s01 == s10 or max(s01, s10) < 2:
            raise ValueError(
                f"Ambiguous pairing for {a} and {b}: set manual override."
            )
        ia, ib = (0, 1) if s01 == 2 else (1, 0)
        matches[a] = [cands[ia]]
        matches[b] = [cands[ib]]
        resolved = {a: cands[ia], b: cands[ib]}

    missing = [p for p, v in matches.items() if not v]
    if missing:
        raise ValueError(f"Patients still without an image: {missing}")

    out["image_path"] = [matches[p][0] for p in out.patient_id]
    if not out.image_path.is_unique:
        raise AssertionError("One image is assigned to two patients")

    fl_all = out.image_path.str.split("/").str[-2].str.lower().map(F2L)
    bad = out[fl_all.notna() & (fl_all != out.stage)]

    out_csv_path = Path(out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv_path, index=False)

    report = {
        "n": len(out),
        "resolved_pairs": resolved,
        "folder_label_disagreements": int(len(bad)),
        "flag_ids": sorted(set(bad.patient_id) | set(resolved)),
    }
    return out, report


def make_synthetic_data(seed: int = 42, num_classes: int = 3) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Generate synthetic linked NAFLD + unlinked ILPD/Cirrhosis data for smoke tests."""
    rng = np.random.default_rng(seed)
    K = num_classes
    N = 87
    props = np.array({3: [0.13, 0.55, 0.32], 5: [0.25, 0.25, 0.20, 0.17, 0.13]}[K])
    props = props / props.sum()
    counts = np.floor(props * N).astype(int)
    counts[0] += N - counts.sum()
    stage = rng.permutation(np.repeat(np.arange(K), counts))
    sev = np.clip(stage / (K - 1) + rng.normal(0, 0.08, N), 0, 1)
    eff = np.array([0.1, 0, 0.2, 0.4, 0.5, 0.3, 0.4, 0.5, -0.5, -0.6, 0.4, 0.2]) * 1.4
    X = rng.normal(size=(N, len(CANON))) + 0.6 * np.outer(stage - stage.mean(), eff)
    df = pd.DataFrame(X, columns=CANON)
    df["sex"] = (df["sex"] > 0).astype(float)
    df.insert(0, "patient_id", [f"P{i:03d}" for i in range(N)])
    df["stage"] = stage
    df["severity"] = sev
    for j, c in enumerate(["steatosis", "fibrosis", "nodularity", "vascular"]):
        df[c] = np.clip(sev + rng.normal(0, 0.25 + 0.05 * j, N), 0, 1).round(2)

    n1 = 580
    s1 = rng.integers(0, 2, n1)
    ilpd = pd.DataFrame(
        {
            "Age": rng.normal(45, 15, n1),
            "Gender": rng.choice(["Male", "Female"], n1),
            "Total_Bilirubin": np.abs(rng.normal(1 + 2 * s1, 1.5)),
            "Alkaline_Phosphotase": np.abs(rng.normal(250 + 120 * s1, 80)),
            "Alamine_Aminotransferase": np.abs(rng.normal(40 + 60 * s1, 30)),
            "Aspartate_Aminotransferase": np.abs(rng.normal(45 + 70 * s1, 35)),
            "Albumin": rng.normal(3.5 - 0.4 * s1, 0.5),
            "Dataset": s1 + 1,
        }
    )
    n2 = 418
    s2 = rng.integers(1, 5, n2)
    cirr = pd.DataFrame(
        {
            "Age": rng.normal(18000, 3000, n2),
            "Sex": rng.choice(["M", "F"], n2),
            "Bilirubin": np.abs(rng.normal(0.8 * s2, 1)),
            "Albumin": rng.normal(4 - 0.2 * s2, 0.4),
            "Alk_Phos": np.abs(rng.normal(1200 + 200 * s2, 500)),
            "SGOT": np.abs(rng.normal(80 + 15 * s2, 30)),
            "Platelets": rng.normal(300 - 30 * s2, 60),
            "Prothrombin": rng.normal(10 + 0.4 * s2, 0.8),
            "Stage": s2,
        }
    )
    return df, {"ilpd": ilpd, "cirrhosis": cirr}


def build_harmonized_data(
    paired_csv: Optional[str | Path] = None,
    ilpd_csv: Optional[str | Path] = None,
    cirrhosis_csv: Optional[str | Path] = None,
    exclude_ids: Optional[list[str]] = None,
    stage_map: Optional[Dict[int, int]] = None,
    marker_cols: Optional[list[str]] = None,
    concept_cols: Optional[list[str]] = None,
    demo_mode: bool = False,
    seed: int = 42,
    num_classes: int = 3,
) -> Dict[str, Any]:
    """Build harmonized NAFLD + external datasets dictionary with unified token vocabulary."""
    exclude_ids = exclude_ids or []
    if demo_mode:
        raw, ext_raw = make_synthetic_data(seed=seed, num_classes=num_classes)
        id_c, st_c, sev_c, img_c = "patient_id", "stage", "severity", None
        concept_cols = ["steatosis", "fibrosis", "nodularity", "vascular"]
        marker_src = marker_all = CANON
    else:
        if paired_csv is None:
            raise ValueError("paired_csv must be provided when demo_mode=False")
        raw = pd.read_csv(paired_csv)
        id_c, st_c, sev_c, img_c = "patient_id", "stage", None, "image_path"
        concept_cols = concept_cols or []
        skip = {id_c, st_c, sev_c, img_c} | set(concept_cols)
        marker_all = [c for c in raw.columns if c not in skip and pd.api.types.is_numeric_dtype(raw[c])]
        marker_src = marker_cols or marker_all
        ext_raw = {}
        for nm, path in [("ilpd", ilpd_csv), ("cirrhosis", cirrhosis_csv)]:
            if path and Path(path).exists():
                ext_raw[nm] = pd.read_csv(path)

    raw_all = raw
    ex = set(map(str, exclude_ids))
    keep_idx = np.where(~raw_all[id_c].astype(str).isin(ex))[0]
    raw = raw_all.iloc[keep_idx].reset_index(drop=True)
    if not raw[id_c].is_unique:
        raise AssertionError("Patient IDs must be unique")

    nafld = harmonize(raw, {c: c for c in marker_src})
    nafld_all = harmonize(raw, {c: c for c in marker_all})
    stage = raw[st_c].values.astype(int)
    if stage_map is not None:
        stage = np.array([stage_map[s] for s in stage])
    K = int(stage.max()) + 1
    sev = raw[sev_c].values.astype(float) if sev_c else stage / max(1, K - 1)

    ext_h = {}
    for nm, df in ext_raw.items():
        sp = ALIGN[nm]
        dfh = harmonize(df, sp["rename"], sp["age_days"])
        lab = to_num(df[sp["label"]]) - sp["label_offset"]
        ok = lab.notna()
        ext_h[nm] = (dfh[ok].reset_index(drop=True), lab[ok].astype(int).values)

    vocab = list(nafld.columns)
    for _, (dfh, _) in ext_h.items():
        for c in dfh.columns:
            if c not in vocab:
                vocab.append(c)

    def to_vocab(dfh: pd.DataFrame) -> np.ndarray:
        M = np.full((len(dfh), len(vocab)), np.nan)
        for j, c in enumerate(vocab):
            if c in dfh:
                M[:, j] = dfh[c].values
        return M

    D: Dict[str, Any] = {
        "ids": raw[id_c].astype(str).values,
        "y": stage,
        "sev": sev,
        "num_classes": K,
        "vocab": vocab,
        "nafld_cols": list(nafld.columns),
        "X_vocab": to_vocab(nafld),
        "ext": {nm: (to_vocab(dfh), lab) for nm, (dfh, lab) in ext_h.items()},
        "image_paths": raw[img_c].values if img_c else None,
        "keep_idx": keep_idx,
        "image_paths_all": raw_all[img_c].values if img_c else None,
        "X_all": nafld_all.values,
        "all_cols": list(nafld_all.columns),
        "concepts": raw[concept_cols].values.astype(float) if concept_cols else None,
        "concept_names": concept_cols,
    }
    D["X_nafld"] = D["X_vocab"][:, : len(D["nafld_cols"])]
    return D
