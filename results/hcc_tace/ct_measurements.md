# Track E – tumour measurements from CT masks (one implementation for both cohorts)

Inputs only; no outcome column was read. Diameter = largest in-plane Feret diameter of the largest tumour.

- **waw_patients_measured**: 233
- **waw_phase_counts**: {1: 126, 2: 74, 3: 30, 0: 3}
- **waw_vs_pyradiomics_same_mask**: {'n': 226, 'spearman': 0.685, 'median_ratio': 1.085, 'median_abs_rel_diff': 0.148}
- **waw_vs_clinical_diameter**: {'n': 233, 'spearman': 0.873, 'median_ratio': 1.1, 'median_abs_rel_diff': 0.118}
- **tcia_patients_measured**: 105
- **tcia_seg_on_first_study**: 105
- **tcia_missing_diameter**: 0
- **tcia_vs_sheet_size**: {'n': 53, 'spearman': 0.646, 'median_ratio': 1.247, 'median_abs_rel_diff': 0.247}
- **waw_diameter_mm**: {'count': 233.0, 'mean': 56.5, 'std': 28.9, 'min': 9.2, '25%': 35.0, '50%': 50.6, '75%': 70.0, 'max': 188.2}
- **tcia_diameter_mm**: {'count': 105.0, 'mean': 87.2, 'std': 50.0, 'min': 22.5, '25%': 48.9, '50%': 71.3, '75%': 119.5, 'max': 279.1}
- **waw_components**: {1: 148, 2: 47, 3: 25, 4: 6, 5: 6, 6: 1}
- **tcia_components**: {1: 90, 2: 8, 3: 1, 4: 2, 5: 1, 6: 2, 7: 1}
