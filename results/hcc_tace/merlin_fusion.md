# Track E – transport Cox + frozen Merlin CT embedding (WAW-TACE internal, E1)

n = 233, deaths = 170. 10 x 5-fold CV, identical folds. Merlin 2,048-d embedding of the tumour-segmented CT series -> 5 PCs fitted inside each training fold.

| model | Harrell C [95 % CI] | Uno C 3 y | AUC 1 y / 2 y / 3 y | cal. slope 1 / 2 / 3 y |
|---|---|---|---|---|
| transport Cox | 0.648 [0.604, 0.694] | 0.645 | 0.730 / 0.709 / 0.665 | 1.49 / 1.3 / 0.96 |
| Merlin-only Cox | 0.573 [0.524, 0.623] | 0.571 | 0.606 / 0.581 / 0.574 | 1.04 / 0.63 / 0.57 |
| late fusion (transport + Merlin) | 0.656 [0.617, 0.708] | 0.652 | 0.740 / 0.706 / 0.680 | 1.48 / 1.17 / 0.87 |

- dC fusion - transport: [-0.013, 0.037] (per repeat mean +0.0082, range [+0.0014, +0.0206])
- dC Merlin-only - transport: [-0.133, -0.016]
- **E1 (internal, Merlin): not supported**
- Frozen bundle `results/hcc_tace/merlin_fusion_bundle.json`, SHA-256 `ac4399418d17a49eca043c5502c4bed894e2e1357ea39dd783ed7adfad14fc0f`; stacker coef per SD {'risk_clinical': 0.424, 'risk_ct': 0.174}. HCC-TACE-Seg outcomes not opened.
