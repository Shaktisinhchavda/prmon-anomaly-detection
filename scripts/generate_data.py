"""
Generate synthetic prmon-style time-series data.

Simulates prmon's TSV output for baseline and anomalous burner runs.
Baseline runs have stable resource usage with realistic noise.
Anomalous runs inject memory spikes, thread count spikes, or I/O bursts.
"""

import os
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

# --- Configuration ---
N_BASELINE = 25
N_ANOMALOUS = 7
TIMESTEPS = 60  # each run has 60 time samples (1 per second)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
BASELINE_DIR = os.path.join(OUTPUT_DIR, "baseline")
ANOMALOUS_DIR = os.path.join(OUTPUT_DIR, "anomalous")

# prmon-style column definitions
COLUMNS = ["Time", "PSS", "RSS", "Vmem", "rchar", "wchar", "nthreads"]


def generate_baseline_run(run_id: int) -> pd.DataFrame:
    """Generate a single baseline (normal) prmon run."""
    t = np.arange(1, TIMESTEPS + 1)

    # Stable memory with slight upward drift + noise
    pss_base = 500_000 + np.random.randint(-20_000, 20_000)
    pss = pss_base + np.cumsum(np.random.normal(200, 800, TIMESTEPS))
    pss = np.clip(pss, 400_000, 700_000)

    rss = pss * (1.1 + np.random.normal(0, 0.02, TIMESTEPS))
    vmem = rss * (2.5 + np.random.normal(0, 0.05, TIMESTEPS))

    # I/O: steady rate with noise
    rchar = np.cumsum(np.random.normal(50_000, 5_000, TIMESTEPS))
    wchar = np.cumsum(np.random.normal(30_000, 3_000, TIMESTEPS))

    nthreads = np.full(TIMESTEPS, 4) + np.random.choice([0, 0, 0, 1], TIMESTEPS)

    df = pd.DataFrame({
        "Time": t,
        "PSS": pss.astype(int),
        "RSS": rss.astype(int),
        "Vmem": vmem.astype(int),
        "rchar": rchar.astype(int),
        "wchar": wchar.astype(int),
        "nthreads": nthreads.astype(int),
    })
    return df


def generate_anomalous_run(run_id: int, anomaly_type: str) -> pd.DataFrame:
    """Generate an anomalous prmon run with a specific anomaly injected."""
    df = generate_baseline_run(run_id)

    # Inject anomaly in the middle portion of the run (steps 20-45)
    anomaly_start = 18
    anomaly_end = 45

    if anomaly_type == "memory_spike":
        # 2.5-3x PSS spike
        multiplier = np.random.uniform(2.5, 3.5)
        df.loc[anomaly_start:anomaly_end, "PSS"] = (
            df.loc[anomaly_start:anomaly_end, "PSS"] * multiplier
        ).astype(int)
        df.loc[anomaly_start:anomaly_end, "RSS"] = (
            df.loc[anomaly_start:anomaly_end, "RSS"] * multiplier
        ).astype(int)

    elif anomaly_type == "thread_spike":
        # Jump from ~4 threads to 16-32
        spike_threads = np.random.randint(16, 33)
        df.loc[anomaly_start:anomaly_end, "nthreads"] = spike_threads

    elif anomaly_type == "io_burst":
        # Massive I/O rate increase
        burst_factor = np.random.uniform(5, 10)
        df.loc[anomaly_start:anomaly_end, "rchar"] = (
            df.loc[anomaly_start:anomaly_end, "rchar"] * burst_factor
        ).astype(int)
        df.loc[anomaly_start:anomaly_end, "wchar"] = (
            df.loc[anomaly_start:anomaly_end, "wchar"] * burst_factor
        ).astype(int)

    return df


def save_prmon_tsv(df: pd.DataFrame, filepath: str):
    """Save a DataFrame in prmon's TSV format."""
    df.to_csv(filepath, sep="\t", index=False)


def main():
    os.makedirs(BASELINE_DIR, exist_ok=True)
    os.makedirs(ANOMALOUS_DIR, exist_ok=True)

    all_runs = []

    # --- Baseline runs ---
    print(f"Generating {N_BASELINE} baseline runs...")
    for i in range(N_BASELINE):
        df = generate_baseline_run(i)
        save_prmon_tsv(df, os.path.join(BASELINE_DIR, f"run_{i:03d}.tsv"))
        df["run_id"] = i
        df["is_anomaly"] = False
        df["anomaly_type"] = "none"
        all_runs.append(df)

    # --- Anomalous runs ---
    anomaly_types = [
        "memory_spike", "memory_spike", "memory_spike",
        "thread_spike", "thread_spike",
        "io_burst", "io_burst",
    ]
    print(f"Generating {N_ANOMALOUS} anomalous runs...")
    for i, atype in enumerate(anomaly_types):
        run_id = N_BASELINE + i
        df = generate_anomalous_run(run_id, atype)
        save_prmon_tsv(df, os.path.join(ANOMALOUS_DIR, f"run_{run_id:03d}_{atype}.tsv"))
        df["run_id"] = run_id
        df["is_anomaly"] = True
        df["anomaly_type"] = atype
        all_runs.append(df)

    # --- Combined dataset ---
    combined = pd.concat(all_runs, ignore_index=True)
    combined_path = os.path.join(OUTPUT_DIR, "combined_dataset.csv")
    combined.to_csv(combined_path, index=False)
    print(f"Combined dataset: {combined_path} ({len(combined)} rows, {combined['run_id'].nunique()} runs)")

    # Summary
    print("\n--- Dataset Summary ---")
    print(f"Baseline runs: {N_BASELINE}")
    print(f"Anomalous runs: {N_ANOMALOUS}")
    print(f"  memory_spike: {anomaly_types.count('memory_spike')}")
    print(f"  thread_spike: {anomaly_types.count('thread_spike')}")
    print(f"  io_burst:     {anomaly_types.count('io_burst')}")
    print(f"Total timesteps: {len(combined)}")


if __name__ == "__main__":
    main()
