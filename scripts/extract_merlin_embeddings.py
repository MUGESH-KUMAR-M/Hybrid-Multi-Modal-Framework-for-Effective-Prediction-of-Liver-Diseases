"""Track E: frozen CT-encoder features (Merlin, StanfordMIMI, MIT licence) for BOTH cohorts.

Run with the separate `merlin` conda env (pip install merlin-vlm SimpleITK pydicom); the main env is not touched:
    ~/miniconda3/envs/merlin/bin/python scripts/extract_merlin_embeddings.py

Pre-specified 2026-12-05 (before any outcome is used):
  * Encoder: Merlin image encoder (I3D ResNet-152, CLIP-trained on 15k abdominal CTs + reports + EHR codes), frozen,
    weights `i3_resnet_clinical_longformer_best_clip_04-02-2024` (all 1,208 tensors checked equal to the checkpoint).
    Merlin's own preprocessing: RAS, 1.5 x 1.5 x 3 mm, HU [-1000, 1000] -> [0, 1], pad/centre-crop 224 x 224 x 160.
    Output: one 2,048-d embedding per patient (fp16 autocast).
  * Which CT, same rule for both cohorts: THE SERIES ON WHICH THE TUMOUR WAS SEGMENTED.
      WAW-TACE      the phase of the hand-drawn tumour mask used by src/hcc/ct_measure.py
                    (data/processed/hcc_tace/waw_ct_measurements.csv, column `phase`)
      HCC-TACE-Seg  the CT series referenced by the patient's DICOM-SEG (ReferencedSeriesSequence), which lies in the
                    pre-TACE study (checked)
Outputs (git-ignored): data/processed/hcc_tace/merlin_{waw,tcia}.npz (ids, embeddings) + merlin_{cohort}_log.csv.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import warnings
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
WAW = REPO / "data/raw/waw_tace"; TCIA = REPO / "data/raw/hcc_tace_seg"; PROC = REPO / "data/processed/hcc_tace"


def load_model():
    from merlin import Merlin
    return Merlin(ImageEmbedding=True).eval().cuda()


def embed(model, nifti_path: str) -> np.ndarray:
    from merlin.data.monai_transforms import ImageTransforms
    x = ImageTransforms({"image": nifti_path})["image"].unsqueeze(0).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return model(x)[0].float().cpu().numpy().ravel()


def waw_jobs():
    meas = pd.read_csv(PROC / "waw_ct_measurements.csv")
    index = {}
    for z in sorted(WAW.glob("ct_scans_*_4_*.zip")):
        for n in zipfile.ZipFile(z).namelist():
            if n.endswith("_scan.nii.gz"):
                index[n.rsplit("/", 1)[1][: -len("_scan.nii.gz")]] = (z, n)
    for pat, phase in zip(meas.PATPRI, meas.phase):
        yield str(pat), index[f"{pat}_{phase}"], {"phase": int(phase)}


def tcia_jobs():
    import pydicom
    s = pd.DataFrame(json.loads((TCIA / "series_index.json").read_text()))
    for pid, g in s.groupby("PatientID"):
        seg = g[g.Modality == "SEG"].iloc[0]
        with zipfile.ZipFile(TCIA / "series" / f"{seg.SeriesInstanceUID}.zip") as z:
            d = pydicom.dcmread(BytesIO(z.read([n for n in z.namelist() if n.lower().endswith(".dcm")][0])),
                                stop_before_pixels=True)
        if "ReferencedSeriesSequence" in d:
            ref, how = d.ReferencedSeriesSequence[0].SeriesInstanceUID, "ReferencedSeriesSequence"
        else:                            # fall back to the CT images the SEG frames were derived from
            ref = referenced_by_source_images(d, g)
            how = "SourceImageSequence or geometry"
        row = g[g.SeriesInstanceUID == ref]
        if len(row) != 1 or row.iloc[0].Modality != "CT":
            raise ValueError(f"{pid}: referenced series {ref} not found as CT")
        r = row.iloc[0]
        pre = r.StudyInstanceUID == seg.StudyInstanceUID and r.StudyDate == g.StudyDate.min()
        yield pid, TCIA / "series" / f"{ref}.zip", {"series": ref, "ref_from": how, "pre_tace_study": bool(pre),
                                                     "n_images": int(r.ImageCount),
                                                     "description": str(r.get("SeriesDescription", ""))}


def referenced_by_source_images(seg, g: pd.DataFrame) -> str:
    """CT series (same study as the SEG) that holds the SOP instances listed in the SEG's DerivationImageSequence."""
    import pydicom
    src = set()
    for f in seg.PerFrameFunctionalGroupsSequence:
        for der in getattr(f, "DerivationImageSequence", []):
            for si in getattr(der, "SourceImageSequence", []):
                src.add(str(si.ReferencedSOPInstanceUID))
    if not src:                          # 1 SEG (HCC_048) has no image reference at all: match by geometry
        return referenced_by_geometry(seg, g)
    hits = {}
    for _, r in g[(g.Modality == "CT") & (g.StudyInstanceUID == seg.StudyInstanceUID)].iterrows():
        with zipfile.ZipFile(TCIA / "series" / f"{r.SeriesInstanceUID}.zip") as z:
            uids = {str(pydicom.dcmread(BytesIO(z.read(n)), stop_before_pixels=True).SOPInstanceUID)
                    for n in z.namelist() if n.lower().endswith(".dcm")}
        hits[r.SeriesInstanceUID] = len(src & uids)
    best = max(hits, key=hits.get)
    if hits[best] < 0.9 * len(src):
        raise ValueError(f"source images not found in one CT series: {hits}")
    return best


def referenced_by_geometry(seg, g: pd.DataFrame) -> str:
    """CT series of the SEG's study with the same pixel spacing whose slice positions contain every SEG frame position
    (must be unique). FrameOfReferenceUID is not used: for HCC_048 it was re-anonymised differently in SEG and CT,
    while the 89 SEG slice positions match one series exactly."""
    import pydicom
    sh = seg.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0]
    seg_z = {round(float(f.PlanePositionSequence[0].ImagePositionPatient[2]), 2)
             for f in seg.PerFrameFunctionalGroupsSequence}
    ok = []
    for _, r in g[(g.Modality == "CT") & (g.StudyInstanceUID == seg.StudyInstanceUID)].iterrows():
        with zipfile.ZipFile(TCIA / "series" / f"{r.SeriesInstanceUID}.zip") as z:
            hd = [pydicom.dcmread(BytesIO(z.read(n)), stop_before_pixels=True)
                  for n in z.namelist() if n.lower().endswith(".dcm")]
        if (np.allclose([float(v) for v in hd[0].PixelSpacing], [float(v) for v in sh.PixelSpacing], atol=1e-3)
                and seg_z <= {round(float(h.ImagePositionPatient[2]), 2) for h in hd}):
            ok.append(r.SeriesInstanceUID)
    if len(ok) != 1:
        raise ValueError(f"geometry match is not unique: {ok}")
    return ok[0]


def to_nifti_waw(job, tmp: Path) -> str:
    z, member = job
    out = tmp / "ct.nii.gz"
    out.write_bytes(zipfile.ZipFile(z).read(member))
    return str(out)


def to_nifti_tcia(zip_path: Path, tmp: Path) -> str:
    import SimpleITK as sitk
    d = tmp / "dcm"; d.mkdir()
    zipfile.ZipFile(zip_path).extractall(d)
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(next(p.parent for p in d.rglob("*.dcm"))))
    img = sitk.ImageSeriesReader(); img.SetFileNames(files)
    out = tmp / "ct.nii.gz"
    sitk.WriteImage(img.Execute(), str(out))
    return str(out)


def run(cohort: str, model):
    jobs = list(waw_jobs() if cohort == "waw" else tcia_jobs())
    ids, embs, log = [], [], []
    t0 = time.time()
    for i, (pid, job, info) in enumerate(jobs):
        with tempfile.TemporaryDirectory(dir=PROC) as tmp:
            path = to_nifti_waw(job, Path(tmp)) if cohort == "waw" else to_nifti_tcia(job, Path(tmp))
            e = embed(model, path)
        if not np.isfinite(e).all():
            raise ValueError(f"{pid}: non-finite embedding")
        ids.append(pid); embs.append(e); log.append({"id": pid, **info, "norm": float(np.linalg.norm(e))})
        if (i + 1) % 25 == 0:
            print(f"{cohort} {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(PROC / f"merlin_{cohort}.npz", ids=np.array(ids), emb=np.stack(embs).astype(np.float32))
    pd.DataFrame(log).to_csv(PROC / f"merlin_{cohort}_log.csv", index=False)
    print(f"{cohort}: {len(ids)} embeddings saved", flush=True)


if __name__ == "__main__":
    PROC.mkdir(parents=True, exist_ok=True)
    m = load_model()
    for c in (sys.argv[1:] or ["waw", "tcia"]):
        run(c, m)
