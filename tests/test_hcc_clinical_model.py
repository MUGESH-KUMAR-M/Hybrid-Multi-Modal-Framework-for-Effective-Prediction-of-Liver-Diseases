"""Track E clinical model: correctness of the survival probabilities and input handling."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter

from src.hcc.clinical_model import (FEATURE_SETS, CoxBundle, albi_score, design, fit_bundle, predict,
                                    raw_from_waw, required_inputs)

WAW = Path("data/raw/waw_tace/clinical_data_wawtace_v2_15_07_2024.xlsx")


def synthetic(n=300, seed=0):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({
        "age": rng.normal(65, 10, n), "female": rng.integers(0, 2, n).astype(float),
        "etiology": rng.choice(["viral", "alcoholic", "other"], n), "lesions_number": rng.integers(1, 4, n).astype(float),
        "largest_diameter_mm": rng.uniform(15, 120, n), "albumin_g_dl": rng.uniform(2.8, 4.8, n),
        "bilirubin_mg_dl": rng.uniform(0.3, 3, n), "afp_ng_ml": np.exp(rng.uniform(0, 9, n)),
        "inr": rng.uniform(0.9, 1.6, n), "creatinine_mg_dl": rng.uniform(0.5, 2, n), "alt_iu_l": rng.uniform(10, 200, n)})
    lp = 0.8 * (albi_score(raw.albumin_g_dl, raw.bilirubin_mg_dl) + 2.5) + 0.3 * np.log10(raw.afp_ng_ml)
    t = rng.exponential(900 / np.exp(lp - lp.mean()))
    c = rng.uniform(800, 3000, n)
    return raw, np.minimum(t, c), (t <= c).astype(int)


def test_albi_formula():
    # albumin 4.0 g/dL, bilirubin 1.0 mg/dL -> 0.66*log10(17.1) - 0.085*40 = -2.586
    assert albi_score(4.0, 1.0) == pytest.approx(-2.586, abs=1e-3)


def test_breslow_baseline_matches_lifelines():
    raw, t, e = synthetic()
    b = fit_bundle(raw, t, e, penalizer=0.0, feature_set="compact")
    x = design(raw)[b.features]
    z = (x - pd.Series(b.mean)) / pd.Series(b.sd)
    m = CoxPHFitter().fit(z.assign(T=t, E=e), "T", "E")
    ref = m.predict_survival_function(z, times=[365, 730, 1095]).T.values
    ours = b.survival(x).values
    assert np.abs(ours - ref).max() < 0.01


def test_predictions_are_monotone_and_ordered():
    raw, t, e = synthetic()
    b = fit_bundle(raw, t, e, penalizer=0.03, feature_set="compact")
    good = {"lesions_number": 1, "largest_diameter_mm": 25, "albumin_g_dl": 4.5, "bilirubin_mg_dl": 0.5, "afp_ng_ml": 5}
    bad = {"lesions_number": 3, "largest_diameter_mm": 100, "albumin_g_dl": 3.0, "bilirubin_mg_dl": 2.5, "afp_ng_ml": 5000}
    pg, pb = predict(b, good), predict(b, bad)
    for p in (pg, pb):
        s = p["survival_probability"]
        assert 1 >= s["1y"] >= s["2y"] >= s["3y"] >= 0
    assert pb["risk_score"] > pg["risk_score"] and pb["survival_probability"]["2y"] < pg["survival_probability"]["2y"]


def test_input_validation_and_bundle_roundtrip(tmp_path):
    raw, t, e = synthetic()
    b = fit_bundle(raw, t, e, penalizer=0.03, feature_set="compact")
    assert required_inputs(b.features) == ["afp_ng_ml", "albumin_g_dl", "bilirubin_mg_dl", "largest_diameter_mm",
                                           "lesions_number"]
    with pytest.raises(ValueError):
        predict(b, {"lesions_number": 1})
    with pytest.raises(ValueError):
        predict(b, {"lesions_number": 1, "largest_diameter_mm": 0, "albumin_g_dl": 4, "bilirubin_mg_dl": 1, "afp_ng_ml": 5})
    out = predict(b, {"lesions_number": 1, "largest_diameter_mm": 500, "albumin_g_dl": 4, "bilirubin_mg_dl": 1,
                      "afp_ng_ml": 5})
    assert any("largest_diameter_mm" in w for w in out["warnings"])
    b.save(tmp_path / "b.json")
    assert CoxBundle.load(tmp_path / "b.json").coef == b.coef


def test_feature_sets_are_subsets():
    assert set(FEATURE_SETS["compact"]) <= set(FEATURE_SETS["full"])


@pytest.mark.skipif(not WAW.exists(), reason="WAW-TACE clinical table not downloaded")
def test_waw_mapping_uses_pre_treatment_columns_only():
    d = pd.read_excel(WAW)
    raw = raw_from_waw(d)
    assert len(raw) == 233 and raw.isna().sum().sum() == 0
    assert set(raw.etiology) == {"viral", "alcoholic", "other"}


def test_ct_features_median_over_phases_and_zero_is_missing():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import numpy as np
    import pandas as pd
    from run_hcc_ct_addon import CT_FEATURES, ct_features
    T = "largest_liver_tumor_shape_"
    rad = pd.DataFrame({"PATPRI": [1, 1, 1, 2],
                        T + "MeshVolume": [8.0, 8.0, np.nan, 64.0], T + "Sphericity": [0.5, 0.7, np.nan, 0.8],
                        "liver_shape_MeshVolume": [1024.0, 1024.0, 0.0, 2048.0],
                        "spleen_shape_MeshVolume": [0.0, 0.0, 0.0, 256.0]})
    f = ct_features(rad)
    assert list(f.columns) == CT_FEATURES
    assert f.loc[1, "log2_tumour_volume"] == 3 and abs(f.loc[1, "tumour_sphericity"] - 0.6) < 1e-12
    assert f.loc[1, "log2_liver_volume"] == 10                    # the 0 (failed segmentation) is ignored
    assert np.isnan(f.loc[1, "log2_spleen_volume"]) and f.loc[2, "log2_spleen_volume"] == 8
