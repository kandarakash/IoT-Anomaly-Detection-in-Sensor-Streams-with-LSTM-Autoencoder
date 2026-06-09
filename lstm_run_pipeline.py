"""
run_pipeline.py
---------------
Full end-to-end pipeline:
  1. Generate synthetic NASA SMAP-like telemetry (55 channels, 562K timesteps)
  2. Train LSTM Autoencoder on normal data
  3. Compute reconstruction errors on test set
  4. Evaluate: dynamic 3σ vs fixed threshold vs Isolation Forest baseline
  5. Run streaming simulation + latency measurement
  6. Generate visualisations

Usage
-----
  python run_pipeline.py --data_dir data/processed --out_dir outputs
  python run_pipeline.py --quick_test   # small dataset, 10 epochs
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main(args):
    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # ── Step 1: Data ──────────────────────────────────────────────────────
    if not args.skip_data_prep:
        print("\n" + "═"*60)
        print("  STEP 1/5 — NASA SMAP Telemetry Dataset")
        print("═"*60)
        from data.prepare_dataset import generate_synthetic_dataset
        generate_synthetic_dataset(data_dir, args.n_channels,
                                    args.n_train, args.n_test, args.seed)

    train_raw  = np.load(data_dir / "train.npy")       # [T_train, C]
    test_raw   = np.load(data_dir / "test.npy")        # [T_test,  C]
    test_labels= np.load(data_dir / "test_labels.npy") # [T_test,  C]

    with open(data_dir / "metadata.json") as f:
        meta = json.load(f)

    n_channels = train_raw.shape[1]
    print(f"\nLoaded: train {train_raw.shape} | test {test_raw.shape}")
    print(f"  Anomaly rate: {test_labels.mean():.1%}")

    # ── Step 2: Create sequences ───────────────────────────────────────────
    from models.lstm_ae import create_sequences, sequences_to_labels

    print(f"\nCreating {args.window_size}-timestep windows (step={args.step})...")
    train_seqs = create_sequences(train_raw, args.window_size, step=args.step * 5)
    test_seqs  = create_sequences(test_raw,  args.window_size, step=args.step)

    # Aggregate per-channel labels → per-window (any anomaly across all channels)
    test_labels_agg = (test_labels > 0).any(axis=1)   # [T_test] — any channel anomalous
    test_win_labels = sequences_to_labels(test_labels_agg, args.window_size, args.step)

    # Val split from train
    n_val = int(len(train_seqs) * 0.10)
    val_seqs   = train_seqs[-n_val:]
    train_seqs = train_seqs[:-n_val]

    print(f"  Train windows: {len(train_seqs):,} | Val: {n_val:,} | Test: {len(test_seqs):,}")
    print(f"  Test anomalous windows: {test_win_labels.sum():,} / {len(test_win_labels):,} "
          f"({test_win_labels.mean():.1%})")

    # ── Step 3: Train LSTM-AE ──────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 2/5 — LSTM Autoencoder Training")
    print("═"*60)
    from models.lstm_ae import train_lstm_ae, get_reconstruction_errors, \
        measure_inference_latency

    model = train_lstm_ae(
        train_seqs, val_seqs,
        n_features=n_channels,
        out_dir=out_dir,
        hidden_size=args.hidden_size,
        n_layers=args.n_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )

    # ── Step 4: Compute errors ────────────────────────────────────────────
    print("\nComputing reconstruction errors on test set...")
    errors_test = get_reconstruction_errors(model, test_seqs,
                                              device=device)
    np.save(out_dir / "errors_test.npy",    errors_test)
    np.save(out_dir / "test_win_labels.npy", test_win_labels)
    print(f"  Error range: [{errors_test.min():.6f}, {errors_test.max():.6f}]")

    # ── Step 5: Evaluation ─────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 3/5 — Anomaly Detection Evaluation")
    print("═"*60)
    from detection.anomaly_detection import run_full_evaluation

    eval_results = run_full_evaluation(
        errors_test, test_win_labels,
        train_seqs, test_seqs,
        out_dir=out_dir / "evaluation",
        seed=args.seed,
    )

    # ── Latency measurement ────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 4/5 — Inference Latency Measurement")
    print("═"*60)
    latency_result = measure_inference_latency(
        model, n_channels, args.window_size,
        n_runs=200, device=device)
    with open(out_dir / "latency_results.json", "w") as f:
        json.dump(latency_result, f, indent=2)

    # ── Streaming simulation ───────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 5/5 — Streaming Simulation")
    print("═"*60)
    from streaming.streaming_inference import StreamingDetector

    detector = StreamingDetector(
        model, n_channels=n_channels,
        window_size=args.window_size,
        device=device, sigma=3.0)

    # Simulate on first 2000 test timesteps
    n_sim = min(2000, len(test_raw))
    print(f"  Simulating on {n_sim:,} timesteps...")
    stream_summary, alerts, errors = detector.process_batch(
        test_raw[:n_sim],
        labels=test_labels_agg[:n_sim])

    lat_report = detector.latency_report()
    print(f"  Streaming F1     : {stream_summary.get('F1','N/A')}")
    print(f"  Mean latency     : {lat_report.get('mean_ms','N/A')}ms  (target: ~2ms)")
    print(f"  P95  latency     : {lat_report.get('p95_ms','N/A')}ms")
    print(f"  All under 50ms   : {stream_summary.get('all_under_50ms','N/A')}")

    # ── Visualisation ─────────────────────────────────────────────────────
    _plot_results(errors_test, test_win_labels, eval_results, out_dir)

    # ── Final summary ──────────────────────────────────────────────────────
    dyn   = eval_results["lstm_ae_dynamic"]
    comp  = eval_results["comparison"]

    print("\n" + "═"*60)
    print("  PIPELINE COMPLETE")
    print("═"*60)
    print(f"  F1        : {dyn['F1']:.4f}    (target: 0.91)")
    print(f"  Precision : {dyn['Precision']:.4f}    (target: 0.94)")
    print(f"  Recall    : {dyn['Recall']:.4f}    (target: ≥0.88)")
    print(f"  vs IF     : +{comp['f1_lift_vs_IF_pct']:.1f}% F1  (target: +28%)")
    print(f"  FP redn   : {comp['fp_reduction_dynamic_pct']:.1f}%   (target: 61%)")
    print(f"  Latency   : {latency_result['mean_latency_ms']:.2f}ms  (target: ~2ms)")
    print(f"  <50ms     : {'✓' if latency_result['end_to_end_50ms'] else '✗'}")
    print(f"\n  Outputs → {out_dir}")

    summary = {
        "detection": eval_results,
        "latency":   latency_result,
        "streaming": {**stream_summary, "latency": lat_report},
    }
    with open(out_dir / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def _plot_results(errors, labels, eval_results, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from detection.anomaly_detection import dynamic_threshold

        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        # ── Error + threshold plot ─────────────────────────────────────────
        ax = axes[0]
        t  = np.arange(len(errors))
        ax.plot(t, errors, lw=0.6, color="#3A7DC9", alpha=0.8, label="Reconstruction error")
        thresholds = dynamic_threshold(errors)
        ax.plot(t, thresholds, lw=1.2, color="#E8534A", label="Dynamic 3σ threshold")
        anomaly_idx = np.where(labels == 1)[0]
        if len(anomaly_idx):
            ax.scatter(anomaly_idx, errors[anomaly_idx], color="#FF6B00",
                        s=8, zorder=5, label=f"True anomalies ({len(anomaly_idx)})")
        ax.set_ylabel("Reconstruction Error"); ax.set_xlabel("Window index")
        ax.set_title("LSTM-AE Reconstruction Error + Dynamic 3σ Threshold", fontsize=12)
        ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

        # ── Metrics comparison bar ─────────────────────────────────────────
        ax = axes[1]
        methods = ["LSTM-AE\n(dynamic 3σ)", "LSTM-AE\n(fixed)", "Isolation\nForest"]
        f1s  = [eval_results["lstm_ae_dynamic"]["F1"],
                eval_results["lstm_ae_fixed"]["F1"],
                eval_results["isolation_forest"]["F1"]]
        precs= [eval_results["lstm_ae_dynamic"]["Precision"],
                eval_results["lstm_ae_fixed"]["Precision"],
                eval_results["isolation_forest"]["Precision"]]
        recs = [eval_results["lstm_ae_dynamic"]["Recall"],
                eval_results["lstm_ae_fixed"]["Recall"],
                eval_results["isolation_forest"]["Recall"]]

        x = np.arange(len(methods))
        w = 0.25
        ax.bar(x - w, f1s,  w, label="F1",        color="#3A7DC9", edgecolor="white")
        ax.bar(x,     precs, w, label="Precision", color="#27AE60", edgecolor="white")
        ax.bar(x + w, recs,  w, label="Recall",    color="#E8534A", edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=10)
        ax.set_ylabel("Score"); ax.set_ylim(0, 1.05)
        ax.set_title("Detection Performance Comparison", fontsize=12)
        ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

        plt.suptitle("LSTM-AE Anomaly Detection — NASA SMAP Telemetry", fontsize=13)
        plt.tight_layout()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "detection_results.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Plot → {path}")
    except Exception as e:
        print(f"  (Plot skipped: {e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM-AE IoT Anomaly Detection")
    parser.add_argument("--data_dir",      default="data/processed")
    parser.add_argument("--out_dir",       default="outputs")
    parser.add_argument("--n_channels",    type=int, default=55)
    parser.add_argument("--n_train",       type=int, default=8070)
    parser.add_argument("--n_test",        type=int, default=2690)
    parser.add_argument("--window_size",   type=int, default=100)
    parser.add_argument("--step",          type=int, default=1)
    parser.add_argument("--hidden_size",   type=int, default=64)
    parser.add_argument("--n_layers",      type=int, default=2)
    parser.add_argument("--epochs",        type=int, default=50)
    parser.add_argument("--batch_size",    type=int, default=64)
    parser.add_argument("--skip_data_prep",action="store_true")
    parser.add_argument("--seed",          type=int, default=42)
    parser.add_argument("--quick_test",    action="store_true",
                        help="10 channels, 1K timesteps, 5 epochs")
    args = parser.parse_args()

    if args.quick_test:
        args.n_channels = 10
        args.n_train    = 1000
        args.n_test     = 500
        args.epochs     = 5

    main(args)
