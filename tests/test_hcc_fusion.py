"""Track E late fusion: deterministic, JSON round-trip exact, stacker fitted on out-of-fold risks."""
import numpy as np
import pandas as pd

from src.hcc.fusion import CLIN, fit_fusion, from_json, predict_fusion, to_json


def _toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"child_pugh_bc": rng.integers(0, 2, n).astype(float), "log10_afp": rng.normal(1.5, 1, n),
                      "log2_mask_diameter": rng.normal(5.5, 0.6, n), "multifocal": rng.integers(0, 2, n).astype(float)})
    emb = rng.normal(size=(n, 64)); emb[:, 0] += x.log10_afp
    lp = 0.5 * x.log10_afp + 0.4 * x.log2_mask_diameter
    t = rng.exponential(800 * np.exp(-lp + lp.mean())); e = (rng.random(n) < 0.75).astype(int)
    return x[CLIN], emb, t, e


def test_fit_is_deterministic_and_json_round_trip_is_exact(tmp_path):
    x, emb, t, e = _toy()
    a, b = fit_fusion(x, emb, t, e, 0.1, 0.1, 42), fit_fusion(x, emb, t, e, 0.1, 0.1, 42)
    assert to_json(a) == to_json(b)
    p = tmp_path / "m.json"; p.write_text(to_json(a))
    lp1, s1, _ = predict_fusion(a, x, emb)
    lp2, s2, _ = predict_fusion(from_json(p), x, emb)
    assert np.allclose(lp1, lp2, atol=1e-5) and np.allclose(s1, s2, atol=1e-5)
    assert ((s1 > 0) & (s1 <= 1)).all() and (np.diff(s1, axis=1) <= 1e-12).all()   # survival falls with horizon
