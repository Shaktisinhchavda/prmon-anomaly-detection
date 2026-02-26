"""
Anomaly detection on prmon time-series data.

Two methods:
1. Z-Score — per-metric, flags individual timesteps where |z| > threshold
2. Isolation Forest — trained on per-run aggregate features, flags entire runs
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SEED = 42
Z_THRESHOLD = 2.5
IF_CONTAMINATION = 0.2  # expect ~20% anomalous runs

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

METRICS = ["PSS", "RSS", "Vmem", "rchar", "wchar", "nthreads"]


def load_combined_data() -> pd.DataFrame:
    """Load the combined dataset."""
    path = os.path.join(DATA_DIR, "combined_dataset.csv")
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {df['run_id'].nunique()} runs")
    return df


# ── Z-Score Detection (per-timestep) ──────────────────────────────────────

def detect_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute z-scores for each metric relative to the global mean/std.
    Flag timesteps where any metric exceeds the threshold.
    """
    result = df.copy()

    for col in METRICS:
        mean = df[col].mean()
        std = df[col].std()
        result[f"{col}_zscore"] = (df[col] - mean) / std

    # Flag: any metric z-score exceeds threshold
    zscore_cols = [f"{c}_zscore" for c in METRICS]
    result["zscore_anomaly"] = result[zscore_cols].abs().max(axis=1) > Z_THRESHOLD

    return result


def zscore_per_run(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate z-score flags to per-run level."""
    # A run is anomalous if >15% of its timesteps are flagged
    run_summary = df.groupby("run_id").agg(
        flagged_frac=("zscore_anomaly", "mean"),
        is_anomaly=("is_anomaly", "first"),
        anomaly_type=("anomaly_type", "first"),
    ).reset_index()

    run_summary["zscore_predicted"] = run_summary["flagged_frac"] > 0.15
    return run_summary


# ── Isolation Forest Detection (per-run) ──────────────────────────────────

def extract_run_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract aggregate features per run for Isolation Forest."""
    agg = df.groupby("run_id").agg(
        pss_mean=("PSS", "mean"),
        pss_max=("PSS", "max"),
        pss_std=("PSS", "std"),
        rss_mean=("RSS", "mean"),
        rss_max=("RSS", "max"),
        vmem_mean=("Vmem", "mean"),
        rchar_max=("rchar", "max"),
        rchar_std=("rchar", "std"),
        wchar_max=("wchar", "max"),
        wchar_std=("wchar", "std"),
        nthreads_mean=("nthreads", "mean"),
        nthreads_max=("nthreads", "max"),
        is_anomaly=("is_anomaly", "first"),
        anomaly_type=("anomaly_type", "first"),
    ).reset_index()
    return agg


def detect_isolation_forest(features_df: pd.DataFrame) -> pd.DataFrame:
    """Run Isolation Forest on per-run features."""
    feature_cols = [c for c in features_df.columns
                    if c not in ("run_id", "is_anomaly", "anomaly_type")]

    X = features_df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=IF_CONTAMINATION,
        random_state=SEED,
    )
    preds = model.fit_predict(X_scaled)  # 1 = normal, -1 = anomaly
    scores = model.decision_function(X_scaled)

    result = features_df.copy()
    result["if_predicted"] = preds == -1  # True = anomaly
    result["if_score"] = scores
    return result


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate(run_results: pd.DataFrame, pred_col: str, method_name: str):
    """Print precision, recall, F1 for a given prediction column."""
    y_true = run_results["is_anomaly"].astype(int)
    y_pred = run_results[pred_col].astype(int)

    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n--- {method_name} ---")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1:        {f1:.3f}")

    return {"method": method_name, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load data
    df = load_combined_data()

    # --- Z-Score ---
    print("\n=== Z-Score Detection ===")
    df_zscore = detect_zscore(df)
    zscore_runs = zscore_per_run(df_zscore)
    zscore_metrics = evaluate(zscore_runs, "zscore_predicted", "Z-Score")

    # Save per-timestep z-score results
    df_zscore.to_csv(os.path.join(RESULTS_DIR, "zscore_timestep_results.csv"), index=False)

    # --- Isolation Forest ---
    print("\n=== Isolation Forest Detection ===")
    features = extract_run_features(df)
    if_results = detect_isolation_forest(features)
    if_metrics = evaluate(if_results, "if_predicted", "Isolation Forest")

    # --- Merge and save per-run results ---
    merged = zscore_runs.merge(
        if_results[["run_id", "if_predicted", "if_score"]],
        on="run_id",
    )
    merged.to_csv(os.path.join(RESULTS_DIR, "detection_results.csv"), index=False)
    print(f"\nResults saved to {RESULTS_DIR}/")

    # Save evaluation metrics
    metrics_df = pd.DataFrame([zscore_metrics, if_metrics])
    metrics_df.to_csv(os.path.join(RESULTS_DIR, "evaluation_metrics.csv"), index=False)
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
