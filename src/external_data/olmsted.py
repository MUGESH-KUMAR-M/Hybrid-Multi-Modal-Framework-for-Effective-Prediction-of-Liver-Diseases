"""Olmsted County NAFLD cohort (R `survival::nafld1/2/3`) -> one row per subject for time-to-event work.

Design (from the package documentation): every adult with a NAFLD diagnosis in 1997-2014 plus
up to 4 age/sex-matched controls, followed forward. All times are days from the index date;
the data are a 90% random sample. NAFLD in this cohort is a *clinical diagnosis* (code-based),
so incident NAFLD among controls is under-ascertained (only diagnosed cases are counted).

Known data defect (verified 2026-12-02 with pyreadr AND an independent R-exported CSV):
in survival 3.8-13 `nafld2`, every "chol" row repeats the "hdl" value of the same visit
(identical distributions, median 48 mg/dL = an HDL-like value) and every "dbp" row repeats
"sbp" (median 136 mmHg). Cholesterol and diastolic BP are therefore NOT usable and are not
exported; HDL and systolic BP are kept. "fib4" is only recorded when >= 2.67 (min 2.67), so it
is exported as a flag (`fib4_high`), not a continuous score.

Columns produced:
    id, case (1 = NAFLD at index), age, sex (1 = male), bmi, weight, height,
    hdl, sbp, smoker, fib4_high          baseline value = last measurement in [-3 years, index]
    t_death, death                       days to death / last follow-up
    t_<event>, e_<event>, prev_<event>   first post-index event (days), event flag, present at/before index
"""
from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

BASELINE_WINDOW_DAYS = (-3 * 365, 0)
EVENTS = ["nafld", "diabetes", "htn", "dyslipidemia", "MI", "stroke", "heart failure", "afib", "ang/isc", "cardiac arrest"]


def load_tables(tar_path: Path, workdir: Path) -> Dict[str, pd.DataFrame]:
    import pyreadr  # optional dependency, only needed here

    rda = workdir / "nafld.rda"     # only this file is extracted from the package tarball
    if not rda.exists():
        with tarfile.open(tar_path) as tf:
            src = tf.extractfile(tf.getmember("survival/data/nafld.rda"))
            rda.write_bytes(src.read())
    r = pyreadr.read_r(str(rda))
    return {k: r[k] for k in ("nafld1", "nafld2", "nafld3")}


def _baseline(n2: pd.DataFrame, test: str, window: Tuple[int, int]) -> pd.Series:
    x = n2[(n2.test == test) & n2.days.between(*window)].sort_values("days")
    return x.groupby("id").value.last()


def build_olmsted(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    n1, n2, n3 = tables["nafld1"].copy(), tables["nafld2"].copy(), tables["nafld3"].copy()
    for t in (n2, n3):
        t["days"] = pd.to_numeric(t["days"], errors="coerce")
    n2["test"] = n2["test"].astype(str)
    n3["event"] = n3["event"].astype(str)
    out = pd.DataFrame({
        "id": n1["id"].astype(int), "case": (n1["id"] == n1["case.id"]).astype(int),
        "age": n1["age"], "sex": n1["male"].astype(int), "bmi": n1["bmi"],
        "weight": n1["weight"], "height": n1["height"],
        "t_death": n1["futime"], "death": n1["status"].astype(int),
    }).set_index("id")
    for test, col in [("hdl", "hdl"), ("sbp", "sbp"), ("smoke", "smoker")]:   # chol/dbp: see module docstring
        out[col] = _baseline(n2, test, BASELINE_WINDOW_DAYS)
    out["sbp"] = out["sbp"].where(out["sbp"].between(60, 280))
    out["fib4_high"] = _baseline(n2, "fib4", BASELINE_WINDOW_DAYS).notna().reindex(out.index, fill_value=False).astype(int)
    for ev in EVENTS:
        e = n3[n3.event == ev]
        first_post = e[e.days > 0].groupby("id").days.min()
        prevalent = e[e.days <= 0].groupby("id").size() > 0
        key = ev.replace(" ", "_").replace("/", "_").lower()
        out[f"prev_{key}"] = prevalent.reindex(out.index, fill_value=False).astype(int)
        t = first_post.reindex(out.index)
        out[f"e_{key}"] = t.notna().astype(int)
        out[f"t_{key}"] = t.fillna(out["t_death"]).clip(upper=out["t_death"])
    return out.reset_index()
