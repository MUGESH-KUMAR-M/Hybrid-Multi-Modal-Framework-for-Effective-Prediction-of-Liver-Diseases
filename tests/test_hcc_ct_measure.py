"""Known-answer checks for the shared CT mask measurement (used identically on WAW-TACE and HCC-TACE-Seg)."""
import numpy as np

from src.hcc.ct_measure import max_axial_diameter, measure


def test_square_diagonal_and_anisotropic_spacing():
    m = np.zeros((3, 20, 20), bool)
    m[1, 5:15, 5:15] = True                                    # 10 x 10 pixels
    assert abs(max_axial_diameter(m, (1.0, 1.0, 1.0)) - np.hypot(10, 10)) < 1e-6   # pixel corners -> 14.14 mm
    assert abs(max_axial_diameter(m, (5.0, 0.5, 2.0)) - np.hypot(5, 20)) < 1e-6    # row 0.5 mm, col 2 mm


def test_volume_components_and_noise_threshold():
    m = np.zeros((20, 40, 40), bool)
    m[2:7, 2:7, 2:7] = True                                    # 125 voxels = 0.125 mL (kept)
    m[10:15, 20:25, 20:25] = True                              # 0.125 mL, separate (kept)
    m[17, 35, 35] = True                                       # 0.001 mL speck (< 0.1 mL: not counted)
    r = measure(m, (1.0, 1.0, 1.0))
    assert r["n_tumour_components"] == 2
    assert abs(r["tumour_volume_ml"] - 0.251) < 1e-9          # total volume still includes every voxel
