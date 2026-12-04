# Track E – paired CT + clinical fusion (WAW-TACE, internal, E1 + E3)

n = 233, deaths = 170. 10 x 5-fold CV, identical folds, out-of-fold predictions. CT block = 4 shape/volume features + 5 PCA components of 93 tumour intensity/texture radiomics (arterial phase; source {'arterial': 219, 'portal_fallback': 12, 'missing': 2}; PCA explains 89% of their variance, fitted inside each training fold). Pre-specification: script docstring.

| model | Harrell C [95 % CI] | Uno C 3 y | AUC 1 y / 2 y / 3 y | cal. slope 1 / 2 / 3 y |
|---|---|---|---|---|
| compact Cox | 0.671 [0.625, 0.714] | 0.670 | 0.736 / 0.723 / 0.714 | 1.36 / 1.13 / 0.92 |
| CT-only Cox | 0.550 [0.500, 0.600] | 0.545 | 0.562 / 0.564 / 0.568 | 0.79 / 0.8 / 0.62 |
| early fusion | 0.650 [0.610, 0.697] | 0.647 | 0.713 / 0.693 / 0.685 | 1.3 / 1.08 / 0.87 |
| late fusion | 0.665 [0.624, 0.709] | 0.663 | 0.730 / 0.715 / 0.705 | 1.33 / 1.1 / 0.89 |
| mHAP-II | 0.637 [0.581, 0.672] | 0.639 | 0.724 / 0.698 / 0.657 | 1.47 / 1.13 / 0.74 |

Paired bootstrap 95 % CI of the C-index difference:

- early fusion vs compact Cox: [-0.037, +0.004]
- late fusion vs compact Cox: [-0.011, +0.004]
- late fusion vs early fusion: [-0.002, +0.028]
- early fusion vs mHAP-II: [-0.017, +0.068]
- late fusion vs mHAP-II: [-0.004, +0.080]
- CT-only Cox vs mHAP-II: [-0.145, -0.009]
- per-repeat dC early fusion - compact Cox: mean -0.0210, range [-0.0316, -0.0087]
- per-repeat dC late fusion - compact Cox: mean -0.0056, range [-0.0140, -0.0006]
- single-lesion subgroup Harrell C: {'compact Cox': 0.703, 'CT-only Cox': 0.587, 'early fusion': 0.688, 'late fusion': 0.699, 'mHAP-II': 0.626}

**E1 (internal): not supported** (best fusion = late fusion; rule: lower 95 % CI of dC vs compact Cox > 0).
**E3 (internal): not supported** (rule: CI of dC late - early excludes 0).

Texture radiomics are the supplied WAW-TACE extraction; the external test needs the same extraction rerun on HCC-TACE-Seg.
