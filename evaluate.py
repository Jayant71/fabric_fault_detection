"""
evaluate.py — Evaluation metrics for time-series anomaly detection.

Metrics
-------
- precision / recall / f1 (sample-level)
- point_adjusted_f1  — standard in TSAD literature; counts a fault segment as
  detected if any sample inside it is flagged
- auc_pr             — area under precision-recall curve
- detection_latency  — median time from segment start to first detection
- false_alarm_rate_per_hour
- per_fault_type_scores (helper for per-class breakdowns)
- find_threshold_for_fpr — calibrate a threshold on validation data
"""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, average_precision_score


# --------------------------------------------------------------------------
@dataclass
class DetectionMetrics:
    precision: float
    recall: float
    f1: float
    pa_precision: float
    pa_recall: float
    pa_f1: float
    auc_pr: float
    median_latency_samples: float
    false_alarms_per_hour: float


# --------------------------------------------------------------------------
def _segments(labels: np.ndarray) -> list[tuple[int, int]]:
    """Return a list of (start, end_exclusive) for contiguous 1-runs."""
    labels = labels.astype(bool)
    if len(labels) == 0:
        return []
    # Pad to detect edges
    diff = np.diff(np.concatenate(([0], labels.view(np.int8), [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


# --------------------------------------------------------------------------
def sample_level_prf1(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return float(p), float(r), float(f)


def point_adjusted_prf1(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    """If any predicted point within a true segment is 1, mark the whole
    segment as detected (point-adjusted evaluation)."""
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool).copy()
    segs = _segments(y_true.astype(np.int8))
    for s, e in segs:
        if y_pred[s:e].any():
            y_pred[s:e] = True
    return sample_level_prf1(y_true.astype(np.int8), y_pred.astype(np.int8))


def auc_pr_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, scores))


def detection_latency(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, list[int | None]]:
    """Median latency in samples between the start of a true segment and the
    first predicted positive within it. Missed segments return None.
    """
    latencies: list[int | None] = []
    for s, e in _segments(y_true.astype(np.int8)):
        pred_slice = y_pred[s:e].astype(bool)
        if pred_slice.any():
            latencies.append(int(np.argmax(pred_slice)))
        else:
            latencies.append(None)
    valid = [lat for lat in latencies if lat is not None]
    median = float(np.median(valid)) if valid else float("nan")
    return median, latencies


def false_alarms_per_hour(
    y_true: np.ndarray, y_pred: np.ndarray, sample_rate_hz: float = 1000.0
) -> float:
    """Count false-positive *segments* (runs of 1s in prediction that do not
    overlap any true segment), divided by total healthy time in hours."""
    true_mask = y_true.astype(bool)
    pred_segs = _segments(y_pred.astype(np.int8))
    false_segments = sum(1 for s, e in pred_segs if not true_mask[s:e].any())
    healthy_samples = int((~true_mask).sum())
    healthy_hours = healthy_samples / sample_rate_hz / 3600.0
    if healthy_hours == 0:
        return float("nan")
    return false_segments / healthy_hours


# --------------------------------------------------------------------------
def compute_all(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
    sample_rate_hz: float = 1000.0,
) -> DetectionMetrics:
    """Compute the full metric set for a single recording or concatenation."""
    p, r, f = sample_level_prf1(y_true, y_pred)
    pap, par, paf = point_adjusted_prf1(y_true, y_pred)
    auc = auc_pr_score(y_true, scores) if scores is not None else float("nan")
    lat, _ = detection_latency(y_true, y_pred)
    far = false_alarms_per_hour(y_true, y_pred, sample_rate_hz)
    return DetectionMetrics(p, r, f, pap, par, paf, auc, lat, far)


def format_metrics(m: DetectionMetrics) -> str:
    return (
        f"  P/R/F1      : {m.precision:.3f} / {m.recall:.3f} / {m.f1:.3f}\n"
        f"  PA P/R/F1   : {m.pa_precision:.3f} / {m.pa_recall:.3f} / {m.pa_f1:.3f}\n"
        f"  AUC-PR      : {m.auc_pr:.3f}\n"
        f"  Median lat. : {m.median_latency_samples:.1f} samples\n"
        f"  FA / hour   : {m.false_alarms_per_hour:.2f}"
    )


# --------------------------------------------------------------------------
def find_threshold_for_fpr(
    val_healthy_scores: np.ndarray, target_fpr: float = 0.01
) -> float:
    """Pick the threshold so that at most `target_fpr` of healthy samples
    exceed it. Use on a validation set of purely healthy data."""
    q = 1.0 - target_fpr
    return float(np.quantile(val_healthy_scores, q))


def scores_to_sample_labels(
    window_scores: np.ndarray,
    signal_length: int,
    window_size: int,
    stride: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Spread per-window scores back to per-sample by max-pooling over
    overlapping windows. Returns (sample_scores, sample_binary)."""
    sample_scores = np.full(signal_length, -np.inf, dtype=np.float32)
    for i, s in enumerate(window_scores):
        start = i * stride
        end = min(start + window_size, signal_length)
        sample_scores[start:end] = np.maximum(sample_scores[start:end], s)
    sample_scores[np.isneginf(sample_scores)] = 0.0
    sample_binary = (sample_scores > threshold).astype(np.int8)
    return sample_scores, sample_binary


def per_sample_scores_to_labels(
    per_sample_scores: np.ndarray,  # (N, L) per-sample recon error
    signal_length: int,
    window_size: int,
    stride: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map per-sample window errors back to per-sample labels, aggregating
    overlapping windows by max."""
    sample_scores = np.full(signal_length, -np.inf, dtype=np.float32)
    for i, row in enumerate(per_sample_scores):
        start = i * stride
        end = start + window_size
        if end > signal_length:
            row = row[: signal_length - start]
            end = signal_length
        sample_scores[start:end] = np.maximum(sample_scores[start:end], row)
    sample_scores[np.isneginf(sample_scores)] = 0.0
    return sample_scores, (sample_scores > threshold).astype(np.int8)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    # Quick self-test with synthetic labels
    rng = np.random.default_rng(0)
    y_true = np.zeros(10_000, dtype=np.int8)
    y_true[2000:2050] = 1
    y_true[7000:7100] = 1

    # Pretend a predictor catches most of segment 1 after 5-sample delay
    # and misses segment 2
    y_pred = np.zeros_like(y_true)
    y_pred[2005:2050] = 1
    # Add some random false positives
    fp_idx = rng.choice(np.where(y_true == 0)[0], size=20, replace=False)
    y_pred[fp_idx] = 1

    scores = rng.random(len(y_true)).astype(np.float32)
    scores[y_true == 1] += 0.5

    m = compute_all(y_true, y_pred, scores)
    print(format_metrics(m))
