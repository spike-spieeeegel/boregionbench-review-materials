# BoRegionBench — Reproducibility Materials

This repository contains evaluation code, benchmark configurations, split manifests, processed record definitions and stored results supporting BoRegionBench. The main evaluation uses 896 records from the cited public PVT compilation. The source-value sensitivity is identified separately.

## Entries

From this extracted directory run:

```text
python tools/prepare_inputs.py
python tools/verify_exec07.py
cd ANONYMOUS_REPRODUCIBILITY_DELIVERY
python tools/portable_physical.py
python tools/physical_multilevel_from_saved.py --material-root . --output verification/physical_multilevel
```

These entries verify the single-record sensitivity, saved roles, source correspondence, physical interval arithmetic and four nominal levels. Verification uses saved arrays. `records/` stores executed checks. The dataset and regional manifests are in `ANONYMOUS_REPRODUCIBILITY_DELIVERY/inputs/`.

## Optional model execution

The same material directory contains the fixed-model, source-selected optimization, API-ablation and physical entries under `tools/`. Their fixed settings are in `configs/`. `tools/africa75_sensitivity.py` in this top-level directory implements the bounded source-value variant using the included `baseline_regional/` predictions. A fresh computation uses a new output directory. The stored variant spans the first regional split and eight default physical holdouts; the main twenty-split grids retain the public compilation fields.

## Source definitions

`source_evidence/EIGHT_SOURCE_DEFINITION_REGISTER.csv` distinguishes source-level definitions, record correspondence and oil identities. Generated source-field tables and graded correspondences support the African record mapping; publication references are in `SOURCE_REFERENCES.md`. Matos Table19 is a source inventory. The complete eight-region/20-split results remain the principal comparison.

## Environment

Python3.12.7; numpy2.1.3; pandas2.2.3; scipy1.13.0; scikit-learn1.7.1; catboost1.2.8; xgboost3.1.2; joblib1.4.2; threadpoolctl3.5.0. One thread per model. Plotting entries additionally use Matplotlib. `FILES.json` lists relative file identities.

## Attribution and access

Andaverde and Ramirez-Dolores2025, dataset version1, DOI https://doi.org/10.17632/6mttycsgbw.1, CC BY4.0. Data attribution and licence information are in `DATA_SOURCE.md`. Source references are in `SOURCE_REFERENCES.md`.

## Local saved-array verification

The three entries above were also checked with Python 3.12.7, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1 and scikit-learn 1.5.1. These checks use stored predictions and perform zero new model fits. The recorded experiment environment above identifies the historical model execution dependencies.
