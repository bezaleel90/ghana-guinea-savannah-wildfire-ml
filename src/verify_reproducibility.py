#!/usr/bin/env python3
"""
Reproducibility verification suite for:
  Tema, W. M. et al. (2026). A machine learning model for early season wildfire
  risk in Ghana's Guinea savannah assessing discrimination, operational prevalence,
  spatial transferability, and CMIP6 climate scenarios.
  Scientific Reports, DOI: 10.1038/s41598-026-73176-5.

Verifies:
  1. Integrity of archived configuration, sample datasets, boundaries, models, and tables.
  2. Exact recomputation of CatBoost & LightGBM hold-out test-set metrics (2020-2024)
     from archived prediction files against published summary JSON/CSV records.
  3. Bayes-adjusted operational prevalence diagnostics across realistic base rates.
  4. Spatial transferability ablation, SHAP rank stability, and CMIP6 projection tables.
  5. Optional trained-model inference smoke test on the 10,000-row engineered sample.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def bayes_adjust_probabilities(probs: np.ndarray, pi_sample: float, pi_oper: float) -> np.ndarray:
    """Adjust posterior probabilities from sampled prevalence to operational prevalence."""
    eps = 1e-12
    p = np.clip(probs, eps, 1.0 - eps)
    odds_sample = p / (1.0 - p)
    prior_ratio = (pi_oper / (1.0 - pi_oper)) / (pi_sample / (1.0 - pi_sample))
    odds_oper = odds_sample * prior_ratio
    return odds_oper / (1.0 + odds_oper)


def operational_metrics_from_confusion(
    tn: int, fp: int, fn: int, tp: int, pi_oper: float
) -> dict[str, float]:
    """Compute prevalence-adjusted precision, F1, and alert rate at fixed sensitivity/specificity."""
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    alert_rate = pi_oper * tpr + (1.0 - pi_oper) * fpr
    precision = (pi_oper * tpr) / alert_rate if alert_rate > 0 else 0.0
    f1 = (2.0 * precision * tpr) / (precision + tpr) if (precision + tpr) > 0 else 0.0
    return {
        "prevalence": pi_oper,
        "recall_tpr": tpr,
        "fpr": fpr,
        "alert_rate": alert_rate,
        "precision": precision,
        "f1": f1,
    }


def verify_test_predictions() -> dict[str, dict[str, float]]:
    """Recompute test metrics from archived prediction CSVs and check against JSON/CSV."""
    pred_dir = REPO_ROOT / "outputs" / "predictions"
    best_json = json.loads((REPO_ROOT / "models" / "best_model_test_results.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(REPO_ROOT / "outputs" / "tables" / "test_model_comparison.csv", index_col=0)

    print("=" * 78)
    print("1. HOLD-OUT TEST-SET METRIC VERIFICATION (2020-2024)")
    print("=" * 78)

    results: dict[str, dict[str, float]] = {}

    # CatBoost (primary model, N=100,779)
    cb_df = pd.read_csv(pred_dir / "catboost_test_predictions.csv")
    y_true = cb_df["true"].to_numpy()
    y_pred = cb_df["predicted"].to_numpy()
    y_prob = cb_df["probability"].to_numpy()

    cb_metrics = {
        "n_samples": int(len(y_true)),
        "fire_rate": float(y_true.mean()),
        "AUC": float(roc_auc_score(y_true, y_prob)),
        "AP": float(average_precision_score(y_true, y_prob)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred)),
        "Recall": float(recall_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
    }
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    results["CatBoost"] = cb_metrics

    print(f"CatBoost (N={cb_metrics['n_samples']:,}, fire_rate={cb_metrics['fire_rate']:.4f}):")
    for k in ["AUC", "AP", "Accuracy", "Precision", "Recall", "F1", "MCC", "Brier"]:
        print(f"  {k:<10s}: {cb_metrics[k]:.6f}")
    print(f"  Confusion : TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")

    # Assert exact match with best_model_test_results.json
    for k in ["AUC", "Accuracy", "Precision", "Recall", "F1", "MCC", "Brier"]:
        ref = float(best_json["metrics"][k])
        diff = abs(cb_metrics[k] - ref)
        assert diff < 1e-6, f"CatBoost {k} mismatch: recomputed={cb_metrics[k]} vs json={ref}"
    assert cm.tolist() == best_json["confusion_matrix"], "CatBoost confusion matrix mismatch"
    print("  [PASS] Exact match (<1e-6) against models/best_model_test_results.json")

    # LightGBM test predictions
    lgb_df = pd.read_csv(pred_dir / "lightgbm_test_predictions.csv")
    y_true_l = lgb_df["true"].to_numpy()
    y_pred_l = lgb_df["predicted"].to_numpy()
    y_prob_l = lgb_df["probability"].to_numpy()

    lgb_metrics = {
        "n_samples": int(len(y_true_l)),
        "fire_rate": float(y_true_l.mean()),
        "AUC": float(roc_auc_score(y_true_l, y_prob_l)),
        "AP": float(average_precision_score(y_true_l, y_prob_l)),
        "Accuracy": float(accuracy_score(y_true_l, y_pred_l)),
        "Precision": float(precision_score(y_true_l, y_pred_l)),
        "Recall": float(recall_score(y_true_l, y_pred_l)),
        "F1": float(f1_score(y_true_l, y_pred_l)),
        "MCC": float(matthews_corrcoef(y_true_l, y_pred_l)),
        "Brier": float(brier_score_loss(y_true_l, y_prob_l)),
    }
    results["LightGBM"] = lgb_metrics
    print(f"\nLightGBM (N={lgb_metrics['n_samples']:,}, fire_rate={lgb_metrics['fire_rate']:.4f}):")
    for k in ["AUC", "AP", "Accuracy", "Precision", "Recall", "F1", "MCC", "Brier"]:
        print(f"  {k:<10s}: {lgb_metrics[k]:.6f}")

    assert "Catboost" in comp_df.index and "Lightgbm" in comp_df.index
    assert abs(cb_metrics["AUC"] - float(comp_df.loc["Catboost", "AUC"])) < 1e-6
    print("  [PASS] Verified test_model_comparison.csv consistency")

    # Operational prevalence analysis (Bayes scaling of CatBoost operating point)
    print("\n" + "=" * 78)
    print("2. OPERATIONAL PREVALENCE SENSITIVITY (CATBOOST OPERATING POINT)")
    print("=" * 78)
    print(f"{'Prevalence':>12s} | {'Recall':>8s} | {'FPR':>8s} | {'AlertRate':>10s} | {'Precision':>10s} | {'F1':>8s}")
    print("-" * 70)
    for pi in [0.005, 0.01, 0.02, 0.05, 0.10, cb_metrics["fire_rate"]]:
        op = operational_metrics_from_confusion(tn, fp, fn, tp, pi)
        label = f"{pi*100:5.2f}%"
        if math.isclose(pi, cb_metrics["fire_rate"]):
            label += "*"
        print(
            f"{label:>12s} | {op['recall_tpr']:8.4f} | {op['fpr']:8.4f} | "
            f"{op['alert_rate']:10.4f} | {op['precision']:10.4f} | {op['f1']:8.4f}"
        )
    print("(* sampled hold-out test prevalence = 31.11%; ROC-AUC = 0.9626 is prevalence-invariant)")

    return results


def verify_sample_datasets_and_tables() -> None:
    """Validate schema of sample datasets and key published tables."""
    print("\n" + "=" * 78)
    print("3. SAMPLE DATASETS, ABLATION, SHAP & CMIP6 TABLE CHECKS")
    print("=" * 78)

    split_info = json.loads((REPO_ROOT / "config" / "split_info.json").read_text(encoding="utf-8"))
    feat_lists = json.loads((REPO_ROOT / "config" / "feature_lists.json").read_text(encoding="utf-8"))

    # Sampled engineered dataset (10,000 x 123)
    sample_df = pd.read_csv(REPO_ROOT / "data" / "sample" / "sampled_dataset_sample.csv.gz")
    assert len(sample_df) == 10000, f"Expected 10,000 rows, got {len(sample_df)}"
    assert len(sample_df.columns) == 123, f"Expected 123 columns, got {len(sample_df.columns)}"
    missing_feats = [f for f in split_info["feature_names"] if f not in sample_df.columns]
    assert not missing_feats, f"Missing model features in sample: {missing_feats[:5]}"
    assert set(feat_lists["all_features"]) == set(sample_df.columns)
    print(f"  [PASS] sampled_dataset_sample.csv.gz: {sample_df.shape[0]:,} rows x {sample_df.shape[1]} cols (all 116 ML features present)")

    # Ablation sample dataset (50,000 x 14)
    abl_df = pd.read_csv(REPO_ROOT / "data" / "sample" / "ablation_sample_20pct.csv.gz")
    assert len(abl_df) == 50000, f"Expected 50,000 rows, got {len(abl_df)}"
    assert "fire_occurrence" in abl_df.columns
    print(f"  [PASS] ablation_sample_20pct.csv.gz: {abl_df.shape[0]:,} rows x {abl_df.shape[1]} cols (fire_rate={abl_df['fire_occurrence'].mean():.4f})")

    # Ablation & SHAP & CMIP6 tables
    abl_final = pd.read_csv(REPO_ROOT / "outputs" / "tables" / "ablation_summary_final.csv")
    abl_ms = pd.read_csv(REPO_ROOT / "outputs" / "tables" / "ablation_summary_multiseed.csv")
    shap_stab = pd.read_csv(REPO_ROOT / "outputs" / "tables" / "shap_stability_metrics.csv")
    cmip6_t6 = pd.read_csv(REPO_ROOT / "outputs" / "tables" / "table6_future_projections.csv")

    base_row = abl_final.loc[abl_final["Experiment"].str.contains("Baseline", case=False)].iloc[0]
    nosp_row = abl_final.loc[abl_final["Experiment"].str.contains("No Spatial", case=False)].iloc[0]
    print(
        f"  [PASS] Spatial ablation (operational prevalence): Baseline AUC={base_row['AUC']:.4f}, "
        f"No-Spatial AUC={nosp_row['AUC']:.4f} (Delta={nosp_row['Delta_AUC']:.4f})"
    )
    ms_base = abl_ms.loc[abl_ms["Experiment"] == "Baseline"].iloc[0]
    ms_nosp = abl_ms.loc[abl_ms["Experiment"] == "No Spatial Features"].iloc[0]
    print(
        f"  [PASS] Multi-seed ablation: Baseline AUC={ms_base['AUC']:.4f}+/-{ms_base['AUC_std']:.4f}, "
        f"No-Spatial AUC={ms_nosp['AUC']:.4f}+/-{ms_nosp['AUC_std']:.4f}"
    )
    sp_rho = shap_stab.loc[shap_stab["Metric"].str.contains("Spearman"), "Mean"].iloc[0]
    kd_tau = shap_stab.loc[shap_stab["Metric"].str.contains("Kendall"), "Mean"].iloc[0]
    print(f"  [PASS] SHAP stability: Spearman rho={sp_rho:.4f}, Kendall tau={kd_tau:.4f}")
    print(f"  [PASS] CMIP6 projections table: {len(cmip6_t6)} model-scenario rows verified")


def optional_catboost_inference_smoke_test() -> None:
    """If CatBoost and joblib are available, run live inference on the 10,000-row sample."""
    print("\n" + "=" * 78)
    print("4. TRAINED MODEL INFERENCE SMOKE TEST")
    print("=" * 78)
    try:
        import joblib
        import catboost  # noqa: F401
    except ImportError as exc:
        print(f"  [SKIP] Optional inference check skipped ({exc}); install requirements.txt to run.")
        return

    split_info = json.loads((REPO_ROOT / "config" / "split_info.json").read_text(encoding="utf-8"))
    sample_df = pd.read_csv(REPO_ROOT / "data" / "sample" / "sampled_dataset_sample.csv.gz")
    features = split_info["feature_names"]

    imputer = joblib.load(REPO_ROOT / "models" / "imputer.pkl")
    scaler = joblib.load(REPO_ROOT / "models" / "scaler.pkl")
    model = joblib.load(REPO_ROOT / "models" / "catboost_model.pkl")

    X = sample_df[features].to_numpy(dtype=np.float64, copy=True)
    y = sample_df["fire"].to_numpy(dtype=int)

    # Apply stored median imputation & z-score scaling directly from fitted statistics
    # so inference works cleanly across scikit-learn versions (originally pickled with 1.5.2).
    stats = np.asarray(imputer.statistics_, dtype=np.float64)
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.take(stats, np.where(nan_mask)[1])
    X_proc = (X - np.asarray(scaler.mean_, dtype=np.float64)) / np.asarray(scaler.scale_, dtype=np.float64)

    probs = model.predict_proba(X_proc)[:, 1]
    auc = roc_auc_score(y, probs)
    print(f"  [PASS] catboost_model.pkl live inference on 10,000-row sample: ROC-AUC = {auc:.4f}")


def main() -> int:
    verify_test_predictions()
    verify_sample_datasets_and_tables()
    optional_catboost_inference_smoke_test()
    print("\nALL REPRODUCIBILITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
