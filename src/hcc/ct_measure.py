"""Track E: tumour measurements from CT segmentation masks, with ONE implementation for both cohorts.

Why: the clinical sheet of HCC-TACE-Seg gives tumour size for only 53/105 patients, and the two cohorts measure size
differently (WAW-TACE: radiologist's axial diameter, portal phase). Measuring both from their masks with the same code
removes that mismatch, and is the CT modality's concrete contribution to the model inputs.

  WAW-TACE      hand-drawn tumour masks (NRRD, one file per tumour: <PATPRI>_<phase>_<k>_tumor_seg.nrrd)
  HCC-TACE-Seg  DICOM-SEG of the pre-TACE study (segment "Mass"; also "Liver")

Measures (per patient, largest tumour = largest 3-D connected component of the tumour mask):
  max_axial_diameter_mm   largest in-plane Feret diameter over all axial slices (as pyradiomics Maximum2DDiameterSlice)
  tumour_volume_ml        all tumour voxels (sum over tumours), liver_volume_ml where a liver mask exists
  n_tumour_components     3-D connected components >= 0.1 ml
"""
from __future__ import annotations

import zipfile
from io import BytesIO
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

MIN_COMPONENT_ML = 0.1


def _feret_2d(mask2d: np.ndarray, spacing_rc: Tuple[float, float]) -> float:
    """Largest distance (mm) between pixel corners of a 2-D mask; convex hull keeps it fast."""
    r, c = np.nonzero(mask2d)
    if r.size == 0:
        return 0.0
    # the 4 corners of every pixel, so a single pixel measures its diagonal (like a mesh-based diameter)
    pts = np.concatenate([np.c_[r + dr, c + dc] for dr in (0, 1) for dc in (0, 1)]).astype(float)
    pts *= np.asarray(spacing_rc, float)
    pts = np.unique(pts, axis=0)
    if len(pts) > 3:
        try:
            pts = pts[ConvexHull(pts).vertices]
        except QhullError:      # collinear points
            pass
    if len(pts) < 2:
        return 0.0
    d = pts[:, None, :] - pts[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


def max_axial_diameter(mask: np.ndarray, spacing_zyx: Tuple[float, float, float]) -> float:
    """mask indexed (z, y, x); spacing in mm, same order."""
    return max((_feret_2d(mask[z], spacing_zyx[1:]) for z in np.nonzero(mask.any(axis=(1, 2)))[0]), default=0.0)


def measure(tumour: np.ndarray, spacing_zyx, liver: Optional[np.ndarray] = None) -> Dict[str, float]:
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    lab, n = ndimage.label(tumour > 0)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) if n else np.array([])
    keep = np.nonzero(sizes * voxel_ml >= MIN_COMPONENT_ML)[0] + 1
    out = {"n_tumour_components": int(len(keep)),
           "tumour_volume_ml": float((tumour > 0).sum() * voxel_ml),
           "max_axial_diameter_mm": np.nan, "largest_tumour_volume_ml": np.nan,
           "liver_volume_ml": float((liver > 0).sum() * voxel_ml) if liver is not None else np.nan}
    if len(keep):
        big = keep[np.argmax(sizes[keep - 1])]
        comp = lab == big
        out["largest_tumour_volume_ml"] = float(comp.sum() * voxel_ml)
        out["max_axial_diameter_mm"] = max_axial_diameter(comp, spacing_zyx)
    return out


# ------------------------------------------------------------------------------------------------ WAW-TACE (NRRD)
def read_nrrd_bytes(raw: bytes):
    """-> (array z,y,x, spacing z,y,x). SimpleITK reads from a file, so a temporary file is used."""
    import tempfile

    import SimpleITK as sitk
    with tempfile.NamedTemporaryFile(suffix=".nrrd") as f:
        f.write(raw); f.flush()
        img = sitk.ReadImage(f.name)
    sx, sy, sz = img.GetSpacing()
    return sitk.GetArrayFromImage(img), (sz, sy, sx)


def waw_tumour_masks(zip_path) -> Dict[Tuple[int, int], list]:
    """{(PATPRI, phase): [zip member, ...]} for every tumour mask in the WAW-TACE zip."""
    out: Dict[Tuple[int, int], list] = {}
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith("_tumor_seg.nrrd"):
                pat, phase = name.rsplit("/", 1)[1].split("_")[:2]
                out.setdefault((int(pat), int(phase)), []).append(name)
    return out


def measure_waw_phase(zip_path, members) -> Dict[str, float]:
    """All tumours of one patient-phase are merged onto one grid (they share the CT geometry)."""
    with zipfile.ZipFile(zip_path) as z:
        arrs = [read_nrrd_bytes(z.read(m)) for m in members]
    shape, spacing = arrs[0][0].shape, arrs[0][1]
    union = np.zeros(shape, bool)
    for a, s in arrs:
        if a.shape != shape or not np.allclose(s, spacing, atol=1e-3):
            raise ValueError(f"mask geometry differs within one patient-phase: {members}")
        union |= a > 0
    m = measure(union, spacing)
    m["n_mask_files"] = len(members)
    return m


# --------------------------------------------------------------------------------------------- HCC-TACE-Seg (SEG)
def read_seg(raw: bytes) -> Tuple[Dict[str, np.ndarray], Tuple[float, float, float]]:
    """DICOM-SEG (binary) -> {segment label: mask (z,y,x)}, spacing (z,y,x). Frames are placed by their z position."""
    import pydicom
    d = pydicom.dcmread(BytesIO(raw))
    if d.SegmentationType != "BINARY":
        raise ValueError("only BINARY SEG supported")
    labels = {int(s.SegmentNumber): str(s.SegmentLabel) for s in d.SegmentSequence}
    px = d.pixel_array.reshape(int(d.NumberOfFrames), int(d.Rows), int(d.Columns))
    pf = d.PerFrameFunctionalGroupsSequence
    seg_no = np.array([int(f.SegmentIdentificationSequence[0].ReferencedSegmentNumber) for f in pf])
    z = np.array([float(f.PlanePositionSequence[0].ImagePositionPatient[2]) for f in pf])
    zs = np.unique(np.round(z, 3))
    dz = float(np.median(np.diff(zs))) if len(zs) > 1 else float(
        d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SliceThickness)
    row, col = (float(v) for v in d.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing)
    zi = np.searchsorted(zs, np.round(z, 3))
    out = {}
    for num, lab in labels.items():
        vol = np.zeros((len(zs), px.shape[1], px.shape[2]), bool)
        for k in np.nonzero(seg_no == num)[0]:
            vol[zi[k]] |= px[k] > 0
        out[lab] = vol
    return out, (abs(dz), row, col)


def measure_tcia_seg(zip_path) -> Dict[str, float]:
    with zipfile.ZipFile(zip_path) as z:
        dcm = [n for n in z.namelist() if n.lower().endswith(".dcm")]
        if len(dcm) != 1:
            raise ValueError(f"expected one SEG object, found {len(dcm)}")
        segs, spacing = read_seg(z.read(dcm[0]))
    tum = segs.get("Mass")
    if tum is None:
        raise ValueError(f"no 'Mass' segment: {list(segs)}")
    m = measure(tum, spacing, segs.get("Liver"))
    m["segments"] = "|".join(segs)
    return m


__all__ = ["measure", "max_axial_diameter", "waw_tumour_masks", "measure_waw_phase", "read_seg", "measure_tcia_seg"]
