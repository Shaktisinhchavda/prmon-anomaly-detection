# Process Resource Monitoring & Anomaly Detection with prmon

Exploring anomaly detection on process-level time-series metrics, using [prmon](https://github.com/HSF/prmon) as the monitoring framework.

## What is prmon?

prmon (process monitor) is a lightweight tool from CERN/HSF that tracks resource consumption of processes over time — CPU, memory (PSS, RSS, Vmem), I/O (rchar, wchar), thread count, and more. It outputs tab-separated time-series files that are easy to analyze programmatically.

prmon includes built-in **burner tests** (`mem-burner`, `io-burner`, `cpu-burner`) that generate reproducible workloads for benchmarking and testing.

## Data Generation

Since prmon requires a Linux environment, we simulate its TSV output format with realistic synthetic data that matches prmon's schema and statistical properties.

**Baseline runs (25):** Stable resource usage with realistic noise — PSS ~500K KB with slight drift, 4 threads, steady I/O rates.

**Anomalous runs (7):** Three types of injected anomalies in the middle portion (t=18–45s) of each run:

| Anomaly Type | Count | What Changes |
|---|---|---|
| Memory spike | 3 | PSS/RSS multiplied 2.5–3.5× |
| Thread spike | 2 | nthreads jumps from ~4 to 16–32 |
| I/O burst | 2 | rchar/wchar multiplied 5–10× |

```bash
python scripts/generate_data.py
```

Produces `data/baseline/`, `data/anomalous/` (individual TSV files), and `data/combined_dataset.csv` (1920 rows × 32 runs).

## Anomaly Detection

Two methods applied, each addressing different aspects:

### Z-Score (Statistical)

Computes per-metric z-scores against the global distribution. A timestep is flagged if any metric exceeds |z| > 2.5. A run is classified as anomalous if >15% of its timesteps are flagged.

```python
for col in METRICS:
    mean, std = df[col].mean(), df[col].std()
    result[f"{col}_zscore"] = (df[col] - mean) / std

result["zscore_anomaly"] = result[zscore_cols].abs().max(axis=1) > Z_THRESHOLD
```

**Strengths:** Simple, interpretable, no training required.  
**Weaknesses:** Assumes roughly normal distribution, univariate (checks metrics independently), sensitive to threshold choice.

### Isolation Forest (Machine Learning)

Extracts per-run aggregate features (mean, max, std of each metric), scales them, and fits an Isolation Forest (200 trees, contamination=0.2).

```python
model = IsolationForest(n_estimators=200, contamination=0.2, random_state=42)
preds = model.fit_predict(X_scaled)
```

**Strengths:** Handles multivariate correlations, no distribution assumptions, robust to feature scaling.  
**Weaknesses:** Contamination parameter needs tuning (must estimate anomaly fraction), less interpretable than z-score.

```bash
python scripts/detect_anomalies.py
```

## Results

Both methods achieved **perfect detection** on this dataset:

| Method | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Z-Score | 7 | 0 | 0 | 25 | 1.000 | 1.000 | 1.000 |
| Isolation Forest | 7 | 0 | 0 | 25 | 1.000 | 1.000 | 1.000 |

### PSS Time Series — Baseline vs Anomalous

![PSS time series](plots/pss_timeseries.png)

Memory-spike anomalies are clearly visible as the three red traces jumping to ~1.3–1.6M KB between t=18–45s, while baseline runs stay in a tight band around ~500K KB.

### Thread Count Time Series

![Thread count](plots/nthreads_timeseries.png)

Thread-spike anomalies show a clear jump from the baseline's ~4 threads to 16–32 threads.

### Isolation Forest Anomaly Scores

![IF scores](plots/if_scores.png)

All anomalous runs (red bars) have negative scores (below the decision boundary), while baseline runs (blue) score positive — clean separation.

### Confusion Matrices

![Confusion matrices](plots/confusion_matrices.png)

### Detection Comparison

![Detection comparison](plots/detection_comparison.png)

Ground truth vs. Z-Score vs. Isolation Forest predictions align perfectly across all 32 runs.

## Discussion

**Why perfect detection?** The injected anomalies (2.5–3.5× memory multiplier, 4–8× thread count, 5–10× I/O) produce large, unambiguous deviations from baseline. This is realistic for gross failures (memory leaks, runaway threads) but not for subtle drift.

**When would methods diverge?**
- **Subtle anomalies** (e.g., 20–30% memory increase) would challenge Z-score first, since it relies on exceeding a fixed threshold. Isolation Forest would likely perform better due to multivariate feature interactions.
- **Correlated anomalies** (e.g., memory + I/O rising together) are invisible to per-metric Z-score but naturally captured by Isolation Forest.
- **Temporal patterns** (slow drift, periodic spikes) would require time-aware methods like LSTM autoencoders or ARIMA residuals — neither method here considers temporal ordering within a run.

**Trade-offs:**

| Aspect | Z-Score | Isolation Forest |
|---|---|---|
| Interpretability | High (clear threshold) | Low (ensemble of trees) |
| Setup complexity | Minimal | Moderate (feature engineering, tuning) |
| Multivariate | No (per-metric) | Yes (joint features) |
| Temporal awareness | Partial (per-timestep) | None (aggregate features) |
| Real-time capable | Yes | Batch only |

**Recommendation:** Use Z-score for real-time alerting with clear per-metric thresholds, and Isolation Forest for post-hoc batch analysis where subtle or multivariate anomalies matter.

## Reproducing

```bash
pip install -r requirements.txt
python scripts/generate_data.py
python scripts/detect_anomalies.py
python scripts/visualize.py
```

## AI Disclosure

| Aspect | Contribution |
|---|---|
| Task design & problem framing | User-defined (assignment specification) |
| Tool selection (prmon, Isolation Forest, Z-score) | User direction + AI suggestions |
| Data generation strategy | User-specified (burner test parameters, anomaly injection approach) |
| Code generation | AI-assisted (Antigravity / Google DeepMind) — reviewed and adapted by user |
| Analysis & interpretation | User-driven, with AI-generated boilerplate |
| Visualization design | AI-generated, refined by user |
| Report writing & documentation | AI-drafted structure, user-edited for accuracy and tone |

> This project was developed with assistance from **Antigravity (Google DeepMind)**, an AI coding assistant. The AI was used for: **code generation**, **pipeline scaffolding**, **plot creation**, and **report drafting**. All design decisions, parameter choices, data interpretation, and final edits were made by the author.
