#!/usr/bin/env python3
"""
Reproducible training, operational prevalence calibration, and multi-seed spatial
ablation pipeline for:
  Tema, W. M. et al. (2026). A machine learning model for early season wildfire
  risk in Ghana's Guinea savannah assessing discrimination, operational prevalence,
  spatial transferability, and CMIP6 climate scenarios.
  Scientific Reports, DOI: 10.1038/s41598-026-73176-5.

Usage:
  # Fast end-to-end reproduction on the archived sample datasets:
  python src/train_and_ablate.py --mode sample

  # Full reproduction on an external Parquet/CSV master table (2001-2024):
  python src/train_and_ablate.py --mode full --data-path path/to/sampled_dataset_with_lags_fwi.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parents[1]


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AUC": float(roc_auc_score(y_true, y_prob)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
    }


def build_models(pos_weight: float, random_state: int = 42, fast: bool = False) -> dict[str, object]:
    """Instantiate the five model families with hyperparameters matching the archived models."""
    models: dict[str, object] = {
        "RandomForest": RandomForestClassifier(
            n_estimators=100 if fast else 300,
            max_depth=20,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64) if fast else (256, 128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            batch_size=256,
            learning_rate="adaptive",
            learning_rate_init=0.001,
            early_stopping=True,
            max_iter=50 if fast else 200,
            random_state=random_state,
        ),
    }

    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(
            iterations=200 if fast else 500,
            depth=6 if fast else 8,
            learning_rate=0.05,
            l2_leaf_reg=3,
            subsample=0.8,
            border_count=128,
            class_weights=[1.0, float(pos_weight)],
            eval_metric="Logloss",
            random_seed=random_state,
            verbose=0,
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=200 if fast else 500,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=float(pos_weight),
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200 if fast else 500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=float(pos_weight),
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    except ImportError:
        pass

    return models


def run_temporal_benchmark(data_path: Path, out_dir: Path, fast: bool = False) -> pd.DataFrame:
    """Run temporal split training (2001-2016 train / 2017-2019 val / 2020-2024 test)."""
    split_info = json.loads((REPO_ROOT / "config" / "split_info.json").read_text(encoding="utf-8"))
    features = split_info["feature_names"]

    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)

    train_df = df[df["year"].isin(split_info["train_years"])]
    val_df = df[df["year"].isin(split_info["val_years"])]
    test_df = df[df["year"].isin(split_info["test_years"])]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = scaler.fit_transform(imputer.fit_transform(train_df[features]))
    y_train = train_df["fire"].to_numpy(dtype=int)
    X_val = scaler.transform(imputer.transform(val_df[features]))
    y_val = val_df["fire"].to_numpy(dtype=int)
    X_test = scaler.transform(imputer.transform(test_df[features]))
    y_test = test_df["fire"].to_numpy(dtype=int)

    pos_rate = float(y_train.mean())
    pos_weight = (1.0 - pos_rate) / max(pos_rate, 1e-6)
    models = build_models(pos_weight=pos_weight, random_state=42, fast=fast)

    rows = []
    for name, clf in models.items():
        if name == "CatBoost":
            clf.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
        else:
            clf.fit(X_train, y_train)
        val_prob = clf.predict_proba(X_val)[:, 1]
        test_prob = clf.predict_proba(X_test)[:, 1]
        val_m = evaluate_predictions(y_val, val_prob)
        test_m = evaluate_predictions(y_test, test_prob)
        rows.append({"Model": name, "Split": "Validation", **val_m})
        rows.append({"Model": name, "Split": "Test", **test_m})

    res_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_dir / "reproduced_model_benchmark.csv", index=False)
    return res_df


def run_spatial_ablation(ablation_path: Path, out_dir: Path, seeds: list[int]) -> pd.DataFrame:
    """Run multi-seed spatial feature ablation (Baseline vs Single-Removal vs No-Spatial)."""
    df = pd.read_csv(ablation_path)
    spatial_feats = [
        "population_density",
        "elevation",
        "landcover_mode",
        "distance_to_roads",
        "distance_to_settlements",
        "slope",
        "nighttime_lights",
    ]
    dynamic_feats = ["t2m", "precipitation", "sp", "swvl1", "swvl2", "ndvi"]
    all_feats = dynamic_feats + spatial_feats

    experiments = {
        "Baseline (All Features)": all_feats,
        "No Spatial Features": dynamic_feats,
        "No population_density": [f for f in all_feats if f != "population_density"],
        "Top 3 Spatial Removed": [
            f for f in all_feats if f not in {"population_density", "elevation", "landcover_mode"}
        ],
    }

    records = []
    for seed in seeds:
        tr, te = train_test_split(
            df, test_size=0.2, stratify=df["fire_occurrence"], random_state=seed
        )
        y_tr = tr["fire_occurrence"].to_numpy(dtype=int)
        y_te = te["fire_occurrence"].to_numpy(dtype=int)
        for exp_name, cols in experiments.items():
            imp = SimpleImputer(strategy="median")
            X_tr = imp.fit_transform(tr[cols])
            X_te = imp.transform(te[cols])
            rf = RandomForestClassifier(
                n_estimators=50, max_depth=16, class_weight="balanced", n_jobs=-1, random_state=seed
            )
            rf.fit(X_tr, y_tr)
            prob = rf.predict_proba(X_te)[:, 1]
            m = evaluate_predictions(y_te, prob)
            records.append({"Experiment": exp_name, "Seed": seed, **m})

    raw_df = pd.DataFrame(records)
    summary = (
        raw_df.groupby("Experiment", as_index=False)
        .agg(
            AUC_mean=("AUC", "mean"),
            AUC_std=("AUC", "std"),
            PR_AUC_mean=("PR_AUC", "mean"),
            F1_mean=("F1", "mean"),
            MCC_mean=("MCC", "mean"),
            Brier_mean=("Brier", "mean"),
        )
        .sort_values("AUC_mean", ascending=False)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "reproduced_spatial_ablation.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Ghana Guinea Savannah Wildfire ML Pipeline")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument("--data-path", type=Path, default=None, help="Path to full master dataset (Parquet/CSV)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "reproduced_runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    if args.mode == "sample":
        data_path = REPO_ROOT / "data" / "sample" / "sampled_dataset_sample.csv.gz"
        fast = True
    else:
        if args.data_path is None:
            raise SystemExit("--data-path is required when --mode full")
        data_path = args.data_path
        fast = False

    print(f"Running temporal 5-model benchmark ({args.mode} mode) on {data_path} ...")
    bench_df = run_temporal_benchmark(data_path=data_path, out_dir=args.out_dir, fast=fast)
    print(bench_df.to_string(index=False))

    abl_path = REPO_ROOT / "data" / "sample" / "ablation_sample_20pct.csv.gz"
    print(f"\nRunning multi-seed spatial ablation on {abl_path} (seeds={args.seeds}) ...")
    abl_df = run_spatial_ablation(ablation_path=abl_path, out_dir=args.out_dir, seeds=args.seeds)
    print(abl_df.to_string(index=False))


if __name__ == "__main__":
    main()
