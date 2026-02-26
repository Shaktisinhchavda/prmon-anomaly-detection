"""
Visualize anomaly detection results.

Generates:
1. Time-series overlay of PSS with anomaly highlights
2. Per-run anomaly scores (Isolation Forest)
3. Confusion matrices for both methods
4. Combined comparison plot
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")

# Style
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "font.family": "sans-serif",
    "font.size": 11,
})


def plot_timeseries_pss(df: pd.DataFrame, run_results: pd.DataFrame):
    """Plot PSS time series for all runs, highlighting anomalies."""
    fig, ax = plt.subplots(figsize=(14, 6))

    anomalous_runs = set(run_results[run_results["is_anomaly"]]["run_id"])

    for run_id, group in df.groupby("run_id"):
        if run_id in anomalous_runs:
            ax.plot(group["Time"], group["PSS"], color="#f85149", alpha=0.7,
                    linewidth=1.5)
        else:
            ax.plot(group["Time"], group["PSS"], color="#58a6ff", alpha=0.25,
                    linewidth=0.8)

    normal_patch = mpatches.Patch(color="#58a6ff", alpha=0.5, label="Baseline runs")
    anomaly_patch = mpatches.Patch(color="#f85149", alpha=0.8, label="Anomalous runs")
    ax.legend(handles=[normal_patch, anomaly_patch], loc="upper left",
              framealpha=0.3, edgecolor="#30363d")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("PSS (KB)")
    ax.set_title("PSS Over Time — Baseline vs Anomalous Runs", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pss_timeseries.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: pss_timeseries.png")


def plot_nthreads_timeseries(df: pd.DataFrame, run_results: pd.DataFrame):
    """Plot nthreads time series highlighting thread-spike anomalies."""
    fig, ax = plt.subplots(figsize=(14, 5))

    anomalous_runs = set(run_results[run_results["is_anomaly"]]["run_id"])

    for run_id, group in df.groupby("run_id"):
        if run_id in anomalous_runs:
            ax.plot(group["Time"], group["nthreads"], color="#f85149", alpha=0.7,
                    linewidth=1.5)
        else:
            ax.plot(group["Time"], group["nthreads"], color="#58a6ff", alpha=0.25,
                    linewidth=0.8)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Thread Count")
    ax.set_title("Thread Count Over Time — Baseline vs Anomalous Runs", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    normal_patch = mpatches.Patch(color="#58a6ff", alpha=0.5, label="Baseline runs")
    anomaly_patch = mpatches.Patch(color="#f85149", alpha=0.8, label="Anomalous runs")
    ax.legend(handles=[normal_patch, anomaly_patch], loc="upper left",
              framealpha=0.3, edgecolor="#30363d")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "nthreads_timeseries.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: nthreads_timeseries.png")


def plot_isolation_forest_scores(run_results: pd.DataFrame):
    """Bar chart of IF anomaly scores per run."""
    fig, ax = plt.subplots(figsize=(14, 5))

    colors = ["#f85149" if a else "#58a6ff"
              for a in run_results["is_anomaly"]]

    ax.bar(run_results["run_id"], run_results["if_score"], color=colors, alpha=0.8)
    ax.axhline(y=0, color="#f0883e", linestyle="--", linewidth=1, alpha=0.7, label="Decision boundary")

    ax.set_xlabel("Run ID")
    ax.set_ylabel("Anomaly Score")
    ax.set_title("Isolation Forest Anomaly Scores by Run", fontsize=14, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(framealpha=0.3, edgecolor="#30363d")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "if_scores.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: if_scores.png")


def plot_confusion_matrices(run_results: pd.DataFrame):
    """Side-by-side confusion matrices for Z-score and IF."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, pred_col, title in [
        (axes[0], "zscore_predicted", "Z-Score"),
        (axes[1], "if_predicted", "Isolation Forest"),
    ]:
        y_true = run_results["is_anomaly"].astype(int)
        y_pred = run_results[pred_col].astype(int)

        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        fn = ((y_true == 1) & (y_pred == 0)).sum()
        tn = ((y_true == 0) & (y_pred == 0)).sum()

        cm = np.array([[tn, fp], [fn, tp]])
        im = ax.imshow(cm, cmap="Blues", aspect="auto")

        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "#c9d1d9"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=18, fontweight="bold", color=color)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Anomaly"])
        ax.set_yticklabels(["Normal", "Anomaly"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title, fontsize=13, fontweight="bold")

    plt.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: confusion_matrices.png")


def plot_detection_comparison(run_results: pd.DataFrame):
    """Combined view: ground truth vs both detection methods."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 6), sharex=True)

    run_ids = run_results["run_id"].values
    bar_kw = dict(width=0.8, alpha=0.85)

    # Ground truth
    axes[0].bar(run_ids,
                run_results["is_anomaly"].astype(int),
                color=["#f85149" if a else "#238636" for a in run_results["is_anomaly"]],
                **bar_kw)
    axes[0].set_ylabel("Ground Truth")
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["Normal", "Anomaly"])
    axes[0].set_title("Detection Comparison Across Runs", fontsize=14, fontweight="bold")

    # Z-score
    axes[1].bar(run_ids,
                run_results["zscore_predicted"].astype(int),
                color=["#f85149" if a else "#238636" for a in run_results["zscore_predicted"]],
                **bar_kw)
    axes[1].set_ylabel("Z-Score")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["Normal", "Anomaly"])

    # Isolation Forest
    axes[2].bar(run_ids,
                run_results["if_predicted"].astype(int),
                color=["#f85149" if a else "#238636" for a in run_results["if_predicted"]],
                **bar_kw)
    axes[2].set_ylabel("Isol. Forest")
    axes[2].set_xlabel("Run ID")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["Normal", "Anomaly"])

    for ax in axes:
        ax.grid(True, axis="x", alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "detection_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: detection_comparison.png")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Load data
    df = pd.read_csv(os.path.join(DATA_DIR, "combined_dataset.csv"))
    run_results = pd.read_csv(os.path.join(RESULTS_DIR, "detection_results.csv"))

    print(f"Loaded {len(df)} timesteps, {len(run_results)} runs\n")

    plot_timeseries_pss(df, run_results)
    plot_nthreads_timeseries(df, run_results)
    plot_isolation_forest_scores(run_results)
    plot_confusion_matrices(run_results)
    plot_detection_comparison(run_results)

    print("\nAll plots saved to plots/")


if __name__ == "__main__":
    main()
