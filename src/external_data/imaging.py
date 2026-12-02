"""Image datasets: AUL (focal lesions), Byra (biopsy steatosis), and the provenance audit
that showed the Mendeley NAFLD images are AUL images.
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
from PIL import Image

AUL_CLASSES = {"Normal": 0, "Benign": 1, "Malignant": 2}


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    root = dest.resolve()
    for m in zf.infolist():
        if m.filename.startswith("__MACOSX") or m.filename.endswith(".DS_Store"):
            continue
        target = (dest / m.filename).resolve()
        if not str(target).startswith(str(root)):
            raise ValueError(f"unsafe path in zip: {m.filename}")
        zf.extract(m, dest)


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def build_aul_manifest(raw: Path, extracted: Path) -> pd.DataFrame:
    """Extract the three AUL zips (once) and list every image with its masks."""
    for cls in AUL_CLASSES:
        if not (extracted / cls / "image").is_dir():
            with zipfile.ZipFile(raw / f"{cls}.zip") as zf:
                _safe_extract(zf, extracted)
    rows = []
    for cls, label in AUL_CLASSES.items():
        for img in sorted((extracted / cls / "image").glob("*.jpg"), key=lambda p: int(p.stem)):
            with Image.open(img) as im:
                w, h = im.size
            seg = extracted / cls / "segmentation"
            rows.append({
                "image_id": f"{cls.lower()}_{img.stem}", "class_name": cls, "label": label,
                "path": str(img.relative_to(extracted)), "width": w, "height": h, "md5": md5(img),
                **{f"mask_{m}": str((seg / m / f"{img.stem}.json").relative_to(extracted))
                   if (seg / m / f"{img.stem}.json").exists() else None for m in ("outline", "liver", "mass")},
            })
    return pd.DataFrame(rows)


def export_byra(mat_path: Path, out_dir: Path) -> pd.DataFrame:
    """Write the 55 x 10 B-mode frames to PNG and return one row per frame."""
    import scipy.io as sio

    d = sio.loadmat(mat_path)["data"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(d.shape[1]):
        rec = d[0, i]
        pid, cls, fat = (int(np.squeeze(rec[k])) for k in ("id", "class", "fat"))
        frames = np.asarray(rec["images"])
        for k in range(frames.shape[0]):
            p = out_dir / f"p{pid:02d}_f{k}.png"
            if not p.exists():
                Image.fromarray(frames[k].astype(np.uint8)).save(p)
            rows.append({"patient_id": pid, "frame": k, "path": p.name, "steatosis": cls, "fat_percent": fat})
    return pd.DataFrame(rows)


def _thumb(path: Path, size: int = 64) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def provenance_audit(query: Iterable[Path], reference: pd.DataFrame, reference_root: Path,
                     near_dup_corr: float = 0.98) -> pd.DataFrame:
    """For every query image: exact (md5) and near-duplicate (thumbnail Pearson r) match in the reference set."""
    query = list(query)
    ref_paths = [reference_root / p for p in reference["path"]]
    R = np.stack([_thumb(p) for p in ref_paths])
    by_md5 = dict(zip(reference["md5"], reference["image_id"]))
    rows: List[dict] = []
    for q in query:
        v = _thumb(q)
        corr = R @ v / v.size
        j = int(corr.argmax())
        rows.append({"query": str(q), "query_folder": q.parent.name, "exact_match": by_md5.get(md5(q)),
                     "nearest": reference["image_id"].iloc[j], "nearest_class": reference["class_name"].iloc[j],
                     "corr": float(corr[j]), "near_duplicate": bool(corr[j] >= near_dup_corr)})
    return pd.DataFrame(rows)
