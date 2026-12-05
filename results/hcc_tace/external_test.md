# Track E – external test on HCC-TACE-Seg (single run, frozen models)

n = 105, deaths = 93, median follow-up 2764 d. Bundles: {'transport_cox_bundle.json': '279d56bcd26d98e6ca114f91cb6e6a8096568f1bcf9473552d8d37a34b576a38', 'merlin_fusion_bundle.json': 'ac4399418d17a49eca043c5502c4bed894e2e1357ea39dd783ed7adfad14fc0f'}.

| model / score | Harrell C [95 % CI] |
|---|---|
| transport Cox | 0.608 [0.537, 0.669] |
| late fusion (transport + Merlin) | 0.618 [0.552, 0.676] |
| Merlin branch alone | 0.586 [0.522, 0.649] |
| Child-Pugh class | 0.531 [0.485, 0.576] |
| BCLC | 0.549 [0.489, 0.605] |
| CLIP score | 0.609 [0.545, 0.666] |
| Okuda | 0.546 [0.488, 0.603] |

Paired bootstrap dC:

- late fusion (transport + Merlin) vs transport Cox: [-0.009, 0.03]
- transport Cox vs CLIP score: [-0.049, 0.048]
- late fusion (transport + Merlin) vs CLIP score: [-0.034, 0.055]

Time-dependent AUC 1 y / 2 y: {'transport Cox': [0.714, 0.644], 'late fusion (transport + Merlin)': [0.72, 0.666], 'CLIP score': [0.756, 0.643]}
Calibration: {'transport Cox': {'cox_slope': 0.44, 'pred_vs_km_1y': [0.641, 0.78], 'pred_vs_km_2y': [0.413, 0.51]}, 'late fusion (transport + Merlin)': {'cox_slope': 0.51, 'pred_vs_km_1y': [0.654, 0.78], 'pred_vs_km_2y': [0.43, 0.51]}}
Inputs outside the WAW-TACE 1-99th percentile range: {'child_pugh_bc': 0, 'log10_afp': 2, 'log2_mask_diameter': 10, 'multifocal': 0}

- **E1 external (Merlin fusion beats transport): not supported**
- **E2 external (transport beats best existing score, CLIP score): not supported**
- **E2 external (fusion beats CLIP score): not supported**
