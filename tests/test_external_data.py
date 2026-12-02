"""Unit tests for src/external_data (synthetic inputs; no downloads needed)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.external_data import registry
from src.external_data.download import fetch_file, sha256
from src.external_data.imaging import provenance_audit
from src.external_data.nhanes import CAP_S1, LSM_F2, _alcohol_g_per_day, add_scores, nhanes3_alcohol_g_per_day
from src.external_data.sas_fixed_width import parse_layout, read_fixed_width, read_mortality

SAS = """
      LENGTH
        SEQN 4
      FORMAT
        ALT  8.1
        PLT  7.1
      ;
     INPUT
        SEQN 1-5
        ALT  6-8
        PLT  9-13
        GRADE 14
     ;
"""


def test_layout_ignores_display_format():
    pos, dec = parse_layout(SAS)
    assert pos == {"SEQN": (1, 5), "ALT": (6, 8), "PLT": (9, 13), "GRADE": (14, 14)}
    assert dec == {}, "FORMAT is display-only and must not create implied decimals"


def test_fixed_width_values_and_reserve_codes(tmp_path):
    (tmp_path / "x.sas").write_text(SAS)
    # ALT 99 is a real value (2 chars in a 3-wide field); 888 fills the field -> reserve code
    (tmp_path / "x.dat").write_text("00001 9900255 1\n00002888285.52\n0000301588888 \n")
    df = read_fixed_width(tmp_path / "x.dat", tmp_path / "x.sas", ["SEQN", "ALT", "PLT", "GRADE"])
    assert df.ALT.tolist()[0] == 99 and np.isnan(df.ALT.tolist()[1]) and df.ALT.tolist()[2] == 15
    assert df.PLT.tolist()[0] == 255 and df.PLT.tolist()[1] == 285.5 and np.isnan(df.PLT.tolist()[2])


def test_mortality_layout(tmp_path):
    line = "00011         1101010                     206206\n"
    (tmp_path / "m.dat").write_text(line)
    m = read_mortality(tmp_path / "m.dat")
    r = m.iloc[0]
    assert (r.SEQN, r.ELIGSTAT, r.MORTSTAT, r.UCOD_LEADING, r.DIABETES, r.HYPERTEN, r.PERMTH_EXM) == (11, 1, 1, 10, 1, 0, 206)


def test_alcohol_grams():
    alq = pd.DataFrame({"ALQ111": [2, 1, 1, 1], "ALQ121": [np.nan, 0, 1, 99], "ALQ130": [np.nan, np.nan, 3, 2]})
    g = _alcohol_g_per_day(alq)
    assert g[0] == 0 and g[1] == 0                     # never drank / not in past year
    assert g[2] == pytest.approx(7 * 3 * 14 / 7)       # daily, 3 drinks -> 42 g/day
    assert np.isnan(g[3])                              # refused frequency -> unknown, not zero


def test_fit_free_scores():
    df = pd.DataFrame({"age": [50], "sex": [1], "alt": [36.0], "ast": [30.0], "platelets": [250.0], "bmi": [30.0],
                       "hba1c": [5.5], "glucose_fasting": [90.0], "triglycerides": [150.0], "ggt": [30.0],
                       "waist_cm": [100.0], "albumin": [4.5]})
    s = add_scores(df).iloc[0]
    assert s.fib4 == pytest.approx(50 * 30 / (250 * 6))
    assert s.hsi == pytest.approx(8 * 36 / 30 + 30)
    x = 0.953 * np.log(150) + 0.139 * 30 + 0.718 * np.log(30) + 0.053 * 100 - 15.745
    assert s.fli == pytest.approx(100 / (1 + np.exp(-x)))


def test_label_cutoffs_are_eddowes_2019():
    assert (CAP_S1, LSM_F2) == (302.0, 8.2)


def test_nhanes3_alcohol_grams():
    d = pd.DataFrame({"MAPE1": [2, 1, 1, 1, 1], "MAPE2": [np.nan, 2, 1, 1, 1],
                      "MAPE3S": [np.nan, np.nan, 365, 999, 52], "MAPE4": [np.nan, np.nan, 3, 2, 88]})
    g = nhanes3_alcohol_g_per_day(d)
    assert g[0] == 0 and g[1] == 0                     # <12 drinks in life / in past year
    assert g[2] == pytest.approx(3 * 14)               # daily, 3 drinks -> 42 g/day (excess for both sexes)
    assert np.isnan(g[3]) and np.isnan(g[4])           # reserve codes -> unknown, not zero


def test_registry_is_nafld_only():
    allowed = {"included", "included-manual", "unverified", "excluded"}
    for d in registry.DATASETS.values():
        assert d.decision in allowed and d.landing_page.startswith("https://")
        for f in d.files:
            assert len(f.sha256) == 64 and f.url.startswith("https://")
        if d.decision in ("included-manual", "unverified"):
            assert d.access_note
        if d.files and d.decision == "excluded":
            assert d.audit_only, f"{d.key}: excluded data may only be downloadable for the audit"
    included = {d.key for d in registry.by_decision("included")}
    assert included == {"nhanes_2017_2018", "nhanes_2021_2023", "nhanes3", "nhanes_mortality", "olmsted_nafld", "byra"}
    for k in ("aul", "mendeley_nafld", "ilpd", "mayo_pbc", "cirrmri600", "nagala", "ad_magnet"):
        assert registry.get(k).decision == "excluded"
    assert {d.key for d in registry.downloadable()} == included
    assert {d.key for d in registry.downloadable(audit=True)} == included | {"aul", "mendeley_nafld"}


def test_fetch_refuses_checksum_mismatch(tmp_path):
    p = tmp_path / "a.bin"; p.write_bytes(b"local")
    rf = registry.RemoteFile("a.bin", "https://example.invalid/a.bin", "0" * 64)
    r = fetch_file(rf, tmp_path)
    assert r["status"].startswith("CHECKSUM MISMATCH") and p.read_bytes() == b"local"
    ok = registry.RemoteFile("a.bin", "https://example.invalid/a.bin", sha256(p))
    assert fetch_file(ok, tmp_path)["status"] == "present"


def test_provenance_audit_finds_copies(tmp_path):
    rng = np.random.default_rng(0)
    ref = []
    for i in range(3):
        a = (rng.random((40, 50)) * 255).astype(np.uint8)
        Image.fromarray(a).save(tmp_path / f"r{i}.png")
        ref.append({"image_id": f"r{i}", "class_name": "Benign", "path": f"r{i}.png",
                    "md5": __import__("hashlib").md5((tmp_path / f"r{i}.png").read_bytes()).hexdigest()})
    q = tmp_path / "q"; q.mkdir()
    (q / "copy.png").write_bytes((tmp_path / "r1.png").read_bytes())
    Image.fromarray((rng.random((40, 50)) * 255).astype(np.uint8)).save(q / "new.png")
    out = provenance_audit([q / "copy.png", q / "new.png"], pd.DataFrame(ref), tmp_path)
    out.index = ["copy", "new"]
    assert out.loc["copy", "exact_match"] == "r1" and out.loc["copy", "near_duplicate"]
    assert out.loc["new", "exact_match"] is None and not out.loc["new", "near_duplicate"]


def test_wuhan_builder_handles_leak_imputation_and_units(tmp_path):
    from src.external_data.wuhan import XLSX, build_wuhan, imputed_mask

    assert imputed_mask(pd.Series([4.48, 367.020523751522, 1.13])).tolist() == [False, True, False]
    raw = pd.DataFrame({
        "I.D. number": [1, 2], "sex": [1, 0], "age": [2, 4], "BMI": [27.6, 22.0], "FMR": [0.39, 0.3],
        "FMR tertiles": [3, 1], "PLT": [170, 250], "ALT": [35, 20], "AST": [21, 20], "UA": [441.4, 366.123456],
        "FBG": [5.0, 4.5], "TC": [5.0, 4.0], "TG": [1.0, 2.0], "HDL-C": [1.0, 1.5], "LDL-C": [3.0, 2.0],
        "SBP": [120, 130], "DBP": [80, 85], "Tobacco use": [0, 1], "Alcohol use": [0, 1], "Hypertension": [0, 1],
        "Diabetes": [0, 1], "NAFLD": [1, 0], "FIB-4 score": [1.2, 0.0], "ASCVD risk score ": [4.8, 9.0]})
    raw.to_excel(tmp_path / XLSX, index=False)
    w = build_wuhan(tmp_path)
    assert "FIB-4 score" not in w.columns and "fib4" not in w.columns      # label-leaking column never exported
    assert w.age.tolist() == [55.0, 75.0]
    assert np.isnan(w.uric_acid[1]) and w.n_imputed_cells_reset.tolist() == [0, 1]
    assert w.glucose[0] == pytest.approx(5.0 * 18.016) and w.triglycerides[0] == pytest.approx(88.57)
    assert w.nafld_strict_eligible.tolist() == [1, 0]
    assert w.hsi[1] == pytest.approx(8 * 20 / 20 + 22.0 + 2 + 2)
