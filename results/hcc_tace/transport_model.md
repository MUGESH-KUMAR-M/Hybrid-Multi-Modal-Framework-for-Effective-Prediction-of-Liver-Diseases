# Track E – transport model (WAW-TACE internal validation; bundle frozen for HCC-TACE-Seg)

n = 233, deaths = 170. 10 x 5-fold CV, identical folds. Inputs: Child-Pugh B/C, log10 AFP, log2 tumour diameter from the CT mask, multifocal. Mask diameter missing: 0 (training-fold median). Mask vs radiologist diameter: Spearman 0.873.

| model | Harrell C [95 % CI] | Uno C 3 y | AUC 1 y / 2 y / 3 y | cal. slope 1 / 2 / 3 y |
|---|---|---|---|---|
| transport Cox (CT-mask diameter) | 0.648 [0.604, 0.694] | 0.645 | 0.730 / 0.709 / 0.665 | 1.49 / 1.3 / 0.96 |
| transport Cox (radiologist diameter) | 0.643 [0.597, 0.690] | 0.641 | 0.693 / 0.699 / 0.681 | 1.26 / 1.26 / 1.1 |
| compact Cox (ALBI) | 0.671 [0.628, 0.714] | 0.670 | 0.736 / 0.723 / 0.714 | 1.36 / 1.13 / 0.92 |
| mHAP-II | 0.637 [0.579, 0.673] | 0.639 | 0.724 / 0.698 / 0.657 | 1.47 / 1.13 / 0.74 |

Paired bootstrap 95 % CI of the C-index difference:

- transport Cox (CT-mask diameter) vs transport Cox (radiologist diameter): [-0.016, +0.022]
- transport Cox (CT-mask diameter) vs compact Cox (ALBI): [-0.051, +0.009]
- transport Cox (CT-mask diameter) vs mHAP-II: [-0.020, +0.065]
- single-lesion subgroup Harrell C: {'transport Cox (CT-mask diameter)': 0.677, 'transport Cox (radiologist diameter)': 0.68, 'compact Cox (ALBI)': 0.703, 'mHAP-II': 0.626}

Frozen bundle: `results/hcc_tace/transport_cox_bundle.json`, SHA-256 `279d56bcd26d98e6ca114f91cb6e6a8096568f1bcf9473552d8d37a34b576a38`. Hazard ratios per SD: {'child_pugh_bc': 1.179, 'log10_afp': 1.279, 'log2_mask_diameter': 1.328, 'multifocal': 1.137}. HCC-TACE-Seg outcomes not opened.
