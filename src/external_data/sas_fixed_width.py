"""Read NHANES III fixed-width .dat files using the column layout in the CDC .sas programs.

The CDC ships each NHANES III data file with a SAS program containing
    INPUT  NAME start-end ...   (column positions)
    FORMAT NAME w.d ...         (display format only - NOT used for reading)
Implied decimals are applied only from an INFORMAT block (the 1988-94 programs have
none: values carry explicit decimals, e.g. platelets "00255" = 255, "285.5" = 285.5).
Fields that fill their whole width with 8s or 9s ("blank but applicable", "don't
know") are NHANES III reserve codes and become NaN.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

_POS = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s+\$?\s*(\d+)(?:-(\d+))?\s*$")
_FMT = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s+Z?(\d+)\.(\d*)\s*$")


def parse_layout(sas_text: str) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, int]]:
    """Return ({var: (start, end)} 1-based inclusive, {var: implied decimals})."""
    positions: Dict[str, Tuple[int, int]] = {}
    decimals: Dict[str, int] = {}
    block = None
    for line in sas_text.splitlines():
        s = line.strip().upper()
        if s in ("INPUT", "INFORMAT", "FORMAT", "LENGTH", "LABEL") or s.startswith(("INPUT ", "INFORMAT ", "FORMAT ")):
            block = s.split()[0]
            continue
        if s.startswith(";"):
            block = None
            continue
        if block == "INPUT":
            m = _POS.match(s)
            if m:
                a = int(m.group(2))
                positions[m.group(1)] = (a, int(m.group(3)) if m.group(3) else a)
        elif block == "INFORMAT":          # FORMAT only controls display, never how input is read
            m = _FMT.match(s)
            if m and m.group(3):
                decimals[m.group(1)] = int(m.group(3))
    return positions, decimals


def _convert(raw: pd.Series, implied: int, width: int) -> pd.Series:
    """Reserve codes fill the whole field (e.g. 888 in a 3-column field), so a real value
    such as ALT = 99 U/L in a 3-column field is kept."""
    s = raw.str.strip()
    has_point = s.str.contains(".", regex=False)
    reserve = (s.str.fullmatch(r"[8.]+|[9.]+") & (s.str.len() == width) & (width >= 2)
               & (~has_point | (width >= 5)))   # a real "8.8" in a 3-column field is kept
    out = pd.to_numeric(s.where(~reserve & (s != "")), errors="coerce")
    if implied:
        out = out.where(has_point, out / (10 ** implied))
    return out


def read_fixed_width(dat_path: Path, sas_path: Path, variables: Iterable[str]) -> pd.DataFrame:
    positions, decimals = parse_layout(Path(sas_path).read_text(errors="replace"))
    variables = [v.upper() for v in variables]
    missing = [v for v in variables if v not in positions]
    if missing:
        raise KeyError(f"not in {Path(sas_path).name} INPUT block: {missing}")
    colspecs = [(positions[v][0] - 1, positions[v][1]) for v in variables]
    raw = pd.read_fwf(dat_path, colspecs=colspecs, names=variables, dtype=str, header=None)
    out = pd.DataFrame({"SEQN": pd.to_numeric(raw["SEQN"], errors="coerce").astype("Int64")} if "SEQN" in variables else {})
    for v in variables:
        if v == "SEQN":
            continue
        a, b = positions[v]
        out[v] = _convert(raw[v].fillna(""), decimals.get(v, 0), b - a + 1)
    return out


def read_mortality(path: Path) -> pd.DataFrame:
    """NCHS 2019 public-use linked mortality file (layout from the NCHS reading programs)."""
    spec = [("SEQN", 0, 14), ("ELIGSTAT", 14, 15), ("MORTSTAT", 15, 16), ("UCOD_LEADING", 16, 19),
            ("DIABETES", 19, 20), ("HYPERTEN", 20, 21), ("PERMTH_INT", 42, 45), ("PERMTH_EXM", 45, 48)]
    raw = pd.read_fwf(path, colspecs=[(a, b) for _, a, b in spec], names=[n for n, _, _ in spec], dtype=str, header=None)
    out = raw.apply(lambda c: pd.to_numeric(c.str.strip().replace({".": np.nan, "": np.nan}), errors="coerce"))
    out["SEQN"] = out["SEQN"].astype("Int64")
    return out
