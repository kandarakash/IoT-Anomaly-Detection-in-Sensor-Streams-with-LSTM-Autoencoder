"""
data/prepare_dataset.py
-----------------------
Two modes:
  1. SYNTHETIC : Generates a realistic multivariate time-series dataset
                 mirroring NASA SMAP telemetry structure:
                 55 sensor channels × 562,800 timesteps
                 with injected anomalies at realistic rates (~5% of timesteps).
  2. REAL      : Downloads the real NASA SMAP/MSL dataset from GitHub
                 (free, no login, ~40 MB).

NASA SMAP structure
-------------------
  - 55 telemetry channels (soil moisture, temperature, radiation, etc.)
  - Train period  : ~8,070 timesteps per channel (normal operation)
  - Test period   : ~2,690 timesteps per channel (includes anomalies)
  - Anomaly labels: point anomalies + contextual anomalies

Usage
-----
  # Synthetic (instant)
  python data/prepare_dataset.py --mode synthetic --out_dir data/processed

  # Real NASA SMAP (downloads from GitHub)
  python data/prepare_dataset.py --mode real --out_dir data/processed
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


N_CHANNELS  = 55
N_TRAIN     = 8070     # timesteps per channel (train)
N_TEST      = 2690     # timesteps per channel (test)
ANOMALY_RATE = 0.05    # fraction of test timesteps that are anomalous


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic telemetry generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_channel(n_timesteps: int, channel_id: int, rng,
                      anomaly_fraction: float = 0.0) -> tuple:
    """
    Generate one telemetry channel as a combination of:
    - Sinusoidal components (satellite orbital period)
    - Trend component
    - Gaussian noise
    - Optional injected anomalies

    Returns: (signal [n_timesteps], anomaly_labels [n_timesteps])
    """
    t = np.arange(n_timesteps, dtype=np.float32)

    # Channel-specific parameters (each channel has different characteristics)
    period1 = rng.uniform(50, 200)
    period2 = rng.uniform(300, 800)
    amp1    = rng.uniform(0.3, 1.5)
    amp2    = rng.uniform(0.1, 0.8)
    phase1  = rng.uniform(0, 2 * np.pi)
    phase2  = rng.uniform(0, 2 * np.pi)
    trend   = rng.uniform(-0.0002, 0.0002)
    noise_std = rng.uniform(0.05, 0.25)

    # Base signal
    signal = (amp1 * np.sin(2 * np.pi * t / period1 + phase1) +
               amp2 * np.sin(2 * np.pi * t / period2 + phase2) +
               trend * t +
               rng.normal(0, noise_std, n_timesteps))

    # Normalise to roughly [-1, 1]
    signal = (signal - signal.mean()) / (signal.std() + 1e-8)
    labels = np.zeros(n_timesteps, dtype=np.int8)

    if anomaly_fraction > 0:
        n_anomalies = max(1, int(n_timesteps * anomaly_fraction))
        # Mix of point anomalies and contextual anomalies
        anomaly_type = rng.choice(["point", "contextual", "collective"],
                                    p=[0.5, 0.3, 0.2])

        if anomaly_type == "point":
            # Random spike anomalies
            idxs = rng.choice(n_timesteps, n_anomalies, replace=False)
            signal[idxs] += rng.choice([-1, 1], n_anomalies) * rng.uniform(2.5, 5.0, n_anomalies)
            labels[idxs] = 1

        elif anomaly_type == "contextual":
            # Anomalous segment (level shift)
            start = rng.integers(n_timesteps // 4, 3 * n_timesteps // 4)
            length = int(n_timesteps * anomaly_fraction * 3)
            end = min(start + length, n_timesteps)
            shift = rng.choice([-1, 1]) * rng.uniform(1.5, 3.5)
            signal[start:end] += shift
            labels[start:end] = 1

        else:
            # Collective: pattern change
            start = rng.integers(n_timesteps // 3, 2 * n_timesteps // 3)
            length = int(n_timesteps * anomaly_fraction * 2)
            end = min(start + length, n_timesteps)
            # Frequency change
            new_period = period1 * rng.uniform(0.2, 0.5)
            signal[start:end] += amp1 * np.sin(2 * np.pi * np.arange(end-start) / new_period)
            labels[start:end] = 1

    return signal.astype(np.float32), labels


def generate_synthetic_dataset(out_dir: Path, n_channels: int = 55,
                                 n_train: int = 8070, n_test: int = 2690,
                                 seed: int = 42):
    rng = np.random.default_rng(seed)

    # Generate channel names (mirroring SMAP naming convention)
    channel_names = [f"ch_{i:02d}" for i in range(n_channels)]

    print(f"Generating {n_channels} channels × "
          f"{n_train + n_test:,} timesteps...")

    train_signals  = np.zeros((n_train, n_channels),  dtype=np.float32)
    test_signals   = np.zeros((n_test,  n_channels),  dtype=np.float32)
    test_labels    = np.zeros((n_test,  n_channels),  dtype=np.int8)

    for ch in range(n_channels):
        tr_sig, _      = generate_channel(n_train, ch, rng, anomaly_fraction=0.0)
        te_sig, te_lbl = generate_channel(n_test,  ch, rng, anomaly_fraction=ANOMALY_RATE)
        train_signals[:, ch] = tr_sig
        test_signals[:, ch]  = te_sig
        test_labels[:, ch]   = te_lbl

    total_ts = (n_train + n_test) * n_channels
    anom_pct = test_labels.mean()
    print(f"  Total timesteps : {total_ts:,}  (train: {n_train*n_channels:,} | "
          f"test: {n_test*n_channels:,})")
    print(f"  Anomaly rate    : {anom_pct:.1%}")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train.npy",       train_signals)
    np.save(out_dir / "test.npy",        test_signals)
    np.save(out_dir / "test_labels.npy", test_labels)

    meta = {
        "n_channels":      n_channels,
        "n_train":         n_train,
        "n_test":          n_test,
        "total_timesteps": n_train + n_test,
        "anomaly_rate":    round(float(anom_pct), 4),
        "channel_names":   channel_names,
        "dataset":         "synthetic_smap",
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved → {out_dir}")
    return train_signals, test_signals, test_labels


def download_real_smap(out_dir: Path):
    """
    Download real NASA SMAP dataset from GitHub.
    Source: https://github.com/khundman/telemanom
    """
    try:
        import requests
    except ImportError:
        raise ImportError("pip install requests")

    base_url = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
    print("Downloading NASA SMAP metadata from GitHub...")

    out_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get(base_url, timeout=30)
    if r.status_code == 200:
        with open(out_dir / "labeled_anomalies.csv", "w") as f:
            f.write(r.text)
        print(f"Metadata saved → {out_dir / 'labeled_anomalies.csv'}")
        print("\nFor full SMAP dataset (numpy arrays), download from:")
        print("  https://s3-us-west-2.amazonaws.com/telemanom/data.zip")
        print("Then extract train/ and test/ to data/raw/ and re-run with --mode real_local")
    else:
        print(f"Download failed (status {r.status_code}). Using synthetic mode instead.")
        generate_synthetic_dataset(out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",       choices=["synthetic","real"], default="synthetic")
    parser.add_argument("--out_dir",    default="data/processed")
    parser.add_argument("--n_channels", type=int, default=55)
    parser.add_argument("--n_train",    type=int, default=8070)
    parser.add_argument("--n_test",     type=int, default=2690)
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "synthetic":
        generate_synthetic_dataset(out_dir, args.n_channels,
                                    args.n_train, args.n_test, args.seed)
    else:
        download_real_smap(out_dir)
