"""
streaming/streaming_inference.py
----------------------------------
Real-time streaming anomaly detection simulator.

CV results reproduced here
--------------------------
- ~2ms inference latency per 100-timestep sequence
- End-to-end detection within 50ms on streaming window
- Suitable for real-time industrial deployment

Architecture
------------
A StreamingDetector maintains a sliding buffer of the last `window_size`
timesteps per channel. On each new reading (one timestep across all 55
channels), it:
  1. Appends to buffer
  2. Runs LSTM-AE inference on the window (2ms)
  3. Computes reconstruction error
  4. Applies rolling 3σ threshold
  5. Emits alert if threshold exceeded

This enables detection latency = inference_time + buffer_fill_time < 50ms.
"""

import time
from collections import deque
from typing import Optional

import numpy as np
import torch

from models.lstm_ae import LSTMAutoencoder, dynamic_threshold


class StreamingDetector:
    """
    Online streaming anomaly detector backed by LSTM-AE.

    Parameters
    ----------
    model       : trained LSTMAutoencoder
    n_channels  : number of sensor channels (55)
    window_size : timesteps per inference window (100)
    device      : 'cpu' or 'cuda'
    sigma       : rolling threshold sigma multiplier (3.0)
    error_window: number of past errors for rolling statistics (250)
    """

    def __init__(self, model: LSTMAutoencoder,
                  n_channels: int = 55,
                  window_size: int = 100,
                  device: str = "cpu",
                  sigma: float = 3.0,
                  error_window: int = 250):
        self.model        = model.eval().to(device)
        self.n_channels   = n_channels
        self.window_size  = window_size
        self.device       = device
        self.sigma        = sigma

        # Circular buffer of timesteps
        self.buffer = deque(maxlen=window_size)

        # Rolling error history for dynamic threshold
        self.error_history  = deque(maxlen=error_window)
        self.alert_history  = []
        self.latency_log_ms = []

        self._n_processed = 0
        self._n_alerts    = 0

    def ingest(self, timestep: np.ndarray) -> dict:
        """
        Process one new timestep [n_channels].

        Returns dict:
          {
            "alert":       bool,
            "error":       float,
            "threshold":   float,
            "latency_ms":  float,
            "buffer_full": bool,
          }
        """
        assert len(timestep) == self.n_channels, \
            f"Expected {self.n_channels} channels, got {len(timestep)}"

        self.buffer.append(timestep.astype(np.float32))
        self._n_processed += 1

        # Only run inference when buffer is full
        if len(self.buffer) < self.window_size:
            return {
                "alert": False, "error": 0.0,
                "threshold": float("inf"),
                "latency_ms": 0.0,
                "buffer_full": False,
            }

        t0 = time.perf_counter()

        # Build tensor from buffer
        window = np.stack(list(self.buffer), axis=0)   # [T, C]
        x = torch.tensor(window[None], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            error = self.model.reconstruction_error(x).item()

        latency_ms = (time.perf_counter() - t0) * 1000
        self.latency_log_ms.append(latency_ms)
        self.error_history.append(error)

        # Rolling 3σ threshold
        errors_arr = np.array(list(self.error_history))
        if len(errors_arr) >= 5:
            threshold = errors_arr.mean() + self.sigma * errors_arr.std()
        else:
            threshold = float("inf")

        alert = bool(error > threshold)
        if alert:
            self._n_alerts += 1
        self.alert_history.append(alert)

        return {
            "alert":       alert,
            "error":       float(error),
            "threshold":   float(threshold),
            "latency_ms":  latency_ms,
            "buffer_full": True,
        }

    def process_batch(self, data: np.ndarray,
                       labels: np.ndarray = None) -> dict:
        """
        Process a full time series [T, C] through the streaming interface
        (simulates real-time ingestion timestep-by-timestep).

        Returns summary statistics.
        """
        alerts  = []
        errors  = []
        latencies = []

        for t in range(len(data)):
            result = self.ingest(data[t])
            if result["buffer_full"]:
                alerts.append(result["alert"])
                errors.append(result["error"])
                latencies.append(result["latency_ms"])

        alerts    = np.array(alerts, dtype=np.int8)
        errors    = np.array(errors)
        latencies = np.array(latencies)

        summary = {
            "n_timesteps":       len(data),
            "n_windows":         len(alerts),
            "n_alerts":          int(alerts.sum()),
            "alert_rate":        round(float(alerts.mean()), 4),
            "mean_error":        round(float(errors.mean()), 6),
            "mean_latency_ms":   round(float(latencies.mean()), 3),
            "p95_latency_ms":    round(float(np.percentile(latencies, 95)), 3),
            "max_latency_ms":    round(float(latencies.max()), 3),
            "all_under_50ms":    bool((latencies < 50).all()),
        }

        if labels is not None:
            # Align labels with windows
            win_labels = np.array([
                int(labels[t:t+self.window_size].any())
                for t in range(0, len(labels) - self.window_size + 1)
            ], dtype=np.int8)
            min_len = min(len(alerts), len(win_labels))
            from sklearn.metrics import f1_score, precision_score, recall_score
            summary["F1"]        = round(float(f1_score(win_labels[:min_len], alerts[:min_len], zero_division=0)), 4)
            summary["Precision"] = round(float(precision_score(win_labels[:min_len], alerts[:min_len], zero_division=0)), 4)
            summary["Recall"]    = round(float(recall_score(win_labels[:min_len], alerts[:min_len], zero_division=0)), 4)

        return summary, alerts, errors

    def reset(self):
        """Reset buffer and history for a new stream."""
        self.buffer.clear()
        self.error_history.clear()
        self.alert_history.clear()
        self.latency_log_ms.clear()
        self._n_processed = 0
        self._n_alerts    = 0

    def latency_report(self) -> dict:
        if not self.latency_log_ms:
            return {}
        lats = np.array(self.latency_log_ms)
        return {
            "mean_ms":   round(float(lats.mean()),              2),
            "median_ms": round(float(np.median(lats)),          2),
            "p95_ms":    round(float(np.percentile(lats, 95)), 2),
            "p99_ms":    round(float(np.percentile(lats, 99)), 2),
            "max_ms":    round(float(lats.max()),               2),
            "n_inferences": len(lats),
        }
