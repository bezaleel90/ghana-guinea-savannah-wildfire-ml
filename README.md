# Early-Season Wildfire Risk Modeling in Ghana's Guinea Savannah

[![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41598--026--73176--5-blue.svg)](https://doi.org/10.1038/s41598-026-73176-5)
[![Journal](https://img.shields.io/badge/Journal-Scientific%20Reports-006699.svg)](https://www.nature.com/articles/s41598-026-73176-5)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

Official reproducibility package (trained models, hold-out test predictions, verified evaluation tables, SHAP interpretability artifacts, spatial boundaries, sample datasets, Google Earth Engine acquisition script, and verification/training code) for the *Scientific Reports* article:

> **A machine learning model for early season wildfire risk in Ghana's Guinea savannah assessing discrimination, operational prevalence, spatial transferability, and CMIP6 climate scenarios**  
> **Wallelgn Melese Tema**\*, Stephen Bradshaw, Emet Arya, Bright Wiredu Nuakoh, Yaw Kwaafo Awuah-Mensah, Wei Hong Tan, Francky Fouedjio, and Ebenezer Afrifa-Yamoah  
> *Scientific Reports* (October 2026) · DOI: [`10.1038/s41598-026-73176-5`](https://doi.org/10.1038/s41598-026-73176-5) · [Nature Article](https://www.nature.com/articles/s41598-026-73176-5)  
> \*Corresponding author: `wallelgn.tema@student.pauwes.dz`

---

## Study Overview

Every dry season (November–March), intense savanna fires burn across northern Ghana's Guinea Savannah (`7.5°N–11.51°N`, `-3.5°E–1.51°E`; `112,049 km²` agro-ecological domain harmonized onto a 1 km grid). Using a 24-year multi-source archive (2001–2024; `971,529` Guinea Savannah fire detections peaking in December and January), this study:

1. **Engineers 116 spatiotemporal predictors** (`16` base climate/soil/vegetation/topographic/human variables, `5` derived meteorological indices, `6` Canadian FWI components, and `90` lag and 4/8/12-month rolling-memory features).
2. **Benchmarks five machine-learning families** (`CatBoost`, `LightGBM`, `XGBoost`, `Random Forest`, and `MLP`) under a strict temporal split (**Train:** 2001–2016, $N=336,731$; **Validation:** 2017–2019, $N=62,488$; **Hold-out Test:** 2020–2024, $N=100,779$).
3. **Evaluates operational prevalence effects**, contrasting prevalence-invariant discrimination (`ROC-AUC`) with threshold- and base-rate-dependent operational precision, F1, and alert rates.
4. **Tests spatial transferability** via multi-seed static-feature ablation experiments and quantifies driver attribution stability with SHAP (`Spearman ρ = 0.9833`, `Kendall τ = 0.9610`).
5. **Projects mid-century (2040–2059) and late-century (2080–2099) wildfire risk** under bias-corrected CMIP6 `MPI-ESM1-2-LR` and `MRI-ESM2-0` scenarios (`SSP2-4.5` and `SSP5-8.5`).

---

## Repository Structure

```text
ghana-guinea-savannah-wildfire-ml/
├── src/
│   ├── verify_reproducibility.py       # Automated audit of test predictions, operational prevalence, ablation, SHAP & CMIP6
│   ├── train_and_ablate.py             # Reproducible temporal 5-model benchmark & multi-seed spatial ablation pipeline
│   └── gee_export.js                   # Original Google Earth Engine export script (MODIS, CHIRPS, FLDAS, TerraClimate, SRTM)
├── config/
│   ├── config.json                     # Portable study-area bounds, key locations & directory configuration
│   ├── feature_lists.json              # Complete 123-column / 116-predictor schema (base, derived, FWI, lags)
│   ├── split_info.json                 # Exact 2001-2016 / 2017-2019 / 2020-2024 split sizes & feature order
│   └── *.json                          # CHIRPS 1 km, FIRMS fire archive & GRID3 settlement metadata
├── data/
│   ├── boundaries/                     # Guinea Savannah GeoJSONs, agro-ecological shapefiles & 1 km study mask
│   ├── sample/                         # 10,000-row 123-col engineered sample (.csv.gz) & 50,000-row ablation sample (.csv.gz)
│   ├── validation_reports/             # Grid resolution, missingness & temporal coverage diagnostics
│   └── README.md                       # Full ~70 GB external data provenance & acquisition guide
├── models/
│   ├── catboost_model.pkl              # Trained CatBoost classifier (1.03 MB)
│   ├── lightgbm_model.pkl              # Trained LightGBM classifier (0.31 MB)
│   ├── xgboost_model.pkl               # Trained XGBoost classifier (4.65 MB)
│   ├── mlp_model.pkl                   # Trained 4-layer MLP classifier (1.68 MB)
│   ├── imputer.pkl / scaler.pkl        # Fitted median imputer & standard scaler
│   ├── feature_names.pkl               # Exact 116-feature ordering
│   ├── best_model_info.json            # Validation selection metadata
│   ├── best_model_test_results.json    # Hold-out test metrics, optimal thresholds & confusion matrix
│   ├── ablation_pickles/               # Serialized multi-seed spatial ablation result objects
│   └── README.md                       # Model details & note on excluded >100 MB Random Forest pickle
├── outputs/
│   ├── predictions/                    # Exact hold-out test-set predictions (CatBoost N=100,779; LightGBM N=100,931)
│   ├── tables/                         # All 39 verified CSV/JSON/TXT publication & diagnostic tables
│   ├── shap/                           # CatBoost & LightGBM SHAP values, importance CSVs, reports & plots
│   └── figures/                        # Core 300-DPI publication-ready figures
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Key Verified Results

### 1. Hold-Out Test Performance (2020–2024; $N = 100,779$, sampled prevalence $= 31.11\%$)

Source: [`outputs/tables/test_model_comparison.csv`](outputs/tables/test_model_comparison.csv) & [`models/best_model_test_results.json`](models/best_model_test_results.json).

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 | MCC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost** | **0.9626** | **0.9131** | 0.7993 | **0.9623** | **0.8733** | **0.8161** | **0.0662** |
| **LightGBM** | 0.9619 | 0.9120 | 0.7982 | 0.9600 | 0.8716 | 0.8135 | 0.0671 |
| **XGBoost** | 0.9603 | 0.9019 | **0.8278** | 0.8645 | 0.8457 | 0.7742 | 0.0711 |
| **Random Forest** | 0.9601 | 0.9094 | 0.8104 | 0.9250 | 0.8639 | 0.8003 | 0.0681 |
| **MLP** | 0.9406 | 0.8899 | 0.8246 | 0.8205 | 0.8226 | 0.7427 | 0.0848 |

*CatBoost hold-out confusion matrix:* `TP = 30,172`, `TN = 61,850`, `FP = 7,575`, `FN = 1,182` (`Average Precision = 0.8819`; Youden optimal threshold $= 0.4280$; F1-optimal threshold $= 0.5445$).

### 2. Spatial Transferability & Feature Ablation

Sources: [`outputs/tables/ablation_summary_final.csv`](outputs/tables/ablation_summary_final.csv) & [`outputs/tables/ablation_summary_multiseed.csv`](outputs/tables/ablation_summary_multiseed.csv).

| Experiment | Hold-Out Operational AUC | $\Delta\text{AUC}$ | Multi-Seed AUC (mean ± SD) |
| :--- | :---: | :---: | :---: |
| **Baseline (All Features)** | **0.9554** | 0.0000 | **0.9352 ± 0.0126** |
| **No `population_density` (Top-1 Spatial)** | 0.9506 ± 0.0014 | +0.0049 | 0.9198 ± 0.0263 |
| **Top-3 Spatial Removed** | 0.9453 ± 0.0016 | +0.0101 | 0.8983 ± 0.0323 |
| **Top-5 Spatial Removed** | 0.9317 ± 0.0019 | +0.0237 | 0.9016 ± 0.0352 |
| **No Spatial Features (Dynamic Only)** | **0.9283 ± 0.0015** | **+0.0271** | **0.9132 ± 0.0252** |

### 3. Consensus Predictors & SHAP Rank Stability

Sources: [`outputs/tables/ensemble_top10_features.csv`](outputs/tables/ensemble_top10_features.csv) & [`outputs/tables/shap_stability_metrics.csv`](outputs/tables/shap_stability_metrics.csv).

- **Multi-seed SHAP rank stability:** Spearman $\rho = 0.9833 \pm 0.0213$; Kendall $\tau = 0.9610 \pm 0.0498$.
- **Top-10 consensus predictors across all 5 model families:** `temp_range`, `population_density`, `sp` (surface pressure), `dmc`, `elevation`, `pdsi`, `slope`, `precipitation_lag3`, `t2m_roll_max_12`, and `t2m_roll_std_12`.

### 4. CMIP6 Future Wildfire Risk Projections

Source: [`outputs/tables/table6_future_projections.csv`](outputs/tables/table6_future_projections.csv).

| CMIP6 Model & Scenario | Mid-Century (2040–2059) | Late-Century (2080–2099) | Absolute Change | Relative Change |
| :--- | :---: | :---: | :---: | :---: |
| **MPI-ESM1-2-LR (SSP2-4.5)** | 0.45 | 0.52 | +0.07 | +15.6% |
| **MPI-ESM1-2-LR (SSP5-8.5)** | 0.45 | 0.61 | +0.16 | **+35.6%** |
| **MRI-ESM2-0 (SSP2-4.5)** | 0.44 | 0.51 | +0.07 | +15.9% |
| **MRI-ESM2-0 (SSP5-8.5)** | 0.44 | 0.59 | +0.15 | **+34.1%** |

---

## Quick Start & Verification

### 1. Environment Setup

```bash
git clone https://github.com/bezaleel90/ghana-guinea-savannah-wildfire-ml.git
cd ghana-guinea-savannah-wildfire-ml
pip install -r requirements.txt
```

### 2. Verify All Published Metrics & Operational Prevalence Curves

```bash
python src/verify_reproducibility.py
```

This script independently recomputes all CatBoost and LightGBM test-set metrics directly from `outputs/predictions/*.csv`, asserts exact agreement (`< 1e-6`) with `models/best_model_test_results.json` and `outputs/tables/test_model_comparison.csv`, prints Bayes-adjusted operational precision/F1 across realistic dry-season prevalences (`0.5%` to `31.11%`), validates the archived sample datasets and SHAP/ablation/CMIP6 tables, and executes a live inference check using `models/catboost_model.pkl`.

### 3. Re-Run Training & Multi-Seed Spatial Ablation

```bash
# Fast reproduction on the archived 10,000-row engineered sample & 50,000-row ablation sample:
python src/train_and_ablate.py --mode sample

# Full reproduction when supplying the full 2001-2024 master Parquet/CSV table:
python src/train_and_ablate.py --mode full --data-path /path/to/sampled_dataset_with_lags_fwi.parquet
```

---

## Data Availability Note

The complete raw and harmonized 1 km NetCDF/CSV archive (~70 GB) and oversized split/model binaries (`random_forest_model.pkl`, `X_train.pkl`) exceed GitHub's 100 MB per-file limit and are excluded from version control. Full data provenance, native resolutions, and public download portals (NASA MODIS/FIRMS, CHIRPS, Copernicus ERA5-Land, FLDAS, TerraClimate, SRTM, WorldPop, GRID3, OSM, CMIP6) are documented in [`data/README.md`](data/README.md), alongside the original Google Earth Engine export script ([`src/gee_export.js`](src/gee_export.js)).

---

## Citation

If you use this repository, trained models, or archived results, please cite:

```bibtex
@article{Tema2026GhanaWildfire,
  author  = {Tema, Wallelgn Melese and Bradshaw, Stephen and Arya, Emet and Nuakoh, Bright Wiredu and Awuah-Mensah, Yaw Kwaafo and Tan, Wei Hong and Fouedjio, Francky and Afrifa-Yamoah, Ebenezer},
  title   = {A machine learning model for early season wildfire risk in Ghana's Guinea savannah assessing discrimination, operational prevalence, spatial transferability, and CMIP6 climate scenarios},
  journal = {Scientific Reports},
  year    = {2026},
  month   = {oct},
  doi     = {10.1038/s41598-026-73176-5},
  url     = {https://www.nature.com/articles/s41598-026-73176-5}
}
```
