# Trained Model Artifacts

This directory contains the serialized machine-learning models, preprocessing transformers, and spatial-ablation result objects from the published *Scientific Reports* study (`10.1038/s41598-026-73176-5`):

| File | Description | Size |
| :--- | :--- | ---: |
| `catboost_model.pkl` | Best-performing CatBoost classifier (`iterations=500`, `depth=8`, `lr=0.05`, `l2_leaf_reg=3`, `subsample=0.8`, `class_weights=[1, 1.944]`, `seed=42`) | 1.03 MB |
| `lightgbm_model.pkl` | Trained LightGBM classifier (116 features) | 0.31 MB |
| `xgboost_model.pkl` | Trained XGBoost classifier (116 features) | 4.65 MB |
| `mlp_model.pkl` | Trained 4-hidden-layer MLP classifier `(256, 128, 64, 32)`, ReLU, Adam, early stopping | 1.68 MB |
| `imputer.pkl` | Fitted `SimpleImputer(strategy='median')` | 3.5 KB |
| `scaler.pkl` | Fitted `StandardScaler()` | 5.5 KB |
| `feature_names.pkl` | Ordered list of the 116 input features | 1.9 KB |
| `best_model_info.json` | Validation-set summary of the selected model | 0.2 KB |
| `best_model_test_results.json` | Hold-out test-set (2020–2024, $N = 100,779$) metrics, optimal thresholds, and confusion matrix | 1.3 KB |
| `ablation_pickles/*.pkl` | Multi-seed spatial ablation outputs (`baseline_results.pkl`, `cumulative_results.pkl`, `single_removal_results.pkl`, `no_spatial_results.pkl`) | 1.10 MB |

## Excluded Oversized Files (>100 MB GitHub Limit)

- `random_forest_model.pkl` (~172.8 MB) and the full preprocessed split arrays (`X_train.pkl` 312.5 MB, `X_val.pkl` 58.0 MB, `X_test.pkl` 93.5 MB) exceed GitHub's 100 MB single-file limit and are therefore omitted from this Git repository.
- All Random Forest evaluation metrics are preserved in `outputs/tables/test_model_comparison.csv` and `outputs/tables/model_performance_summary.csv`, and all models (including Random Forest) can be re-trained via `src/train_and_ablate.py`.

## Compatibility Note

The `.pkl` files were serialized with `scikit-learn==1.5.2`, `catboost`, `lightgbm`, and `xgboost`. For exact binary deserialization without version warnings, install the pinned ranges in `requirements.txt`.
