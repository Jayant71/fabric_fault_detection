"""
classical_baselines.py — Strong non-DL baselines.

Three detectors:

1. HampelVotingDetector
   Per-channel Hampel filter; a sample is declared faulty if >= `min_votes`
   channels flag it. Adds hysteresis by requiring the flag to persist for
   `min_duration` samples to avoid single-point false alarms.

2. IsolationForestDetector
   Extract windowed statistical features per channel, concatenate across
   sensors, fit an IsolationForest on healthy windows, score new windows.

3. OneClassSVMDetector
   Same feature pipeline, RBF One-Class SVM.

All detectors share a common interface: fit(healthy_recordings) /
score(recording_or_windows) / predict(recording_or_windows).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import skew, kurtosis
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from preprocessing import per_instance_zscore
from config import N_BASELINE_SAMPLES, WINDOW_SIZE, WINDOW_STRIDE


# =========================================================================
# 1. Hampel + voting detector
# =========================================================================
class HampelVotingDetector:
    """Classical detector for multi-sensor spikes on drifting baselines.

    Pipeline applied inside the detector:
      1. Rolling-median detrending to remove slow environmental drift (drift
         is a low-frequency signal; a long rolling median separates it from
         millisecond-scale fault spikes).
      2. Robust noise scale estimation per channel via MAD on the detrended
         signal.
      3. Flag any sample that deviates from zero (in the detrended signal) by
         more than `k` MADs.
      4. Vote across the 11 sensors and apply min-duration hysteresis.

    This is the recommended classical baseline for your data. Unlike the raw
    Hampel filter, it does not suffer from "self-absorption" of wide spikes
    because detection is against a global noise scale, not a rolling median.
    """

    def __init__(
        self,
        k: float = 4.0,  # threshold in MAD-derived sd
        min_votes: int = 1,
        min_duration: int = 2,
        detrend_window: int = 301,
        detrend: bool = True,
    ):
        self.k = k
        self.min_votes = min_votes
        self.min_duration = min_duration
        self.detrend_window = detrend_window
        self.detrend = detrend

    def fit(self, healthy_recordings=None):
        """Unsupervised; noise scale is estimated per-recording at score time."""
        return self

    # ------------------------------------------------------------------
    def _flags(self, signal: np.ndarray) -> np.ndarray:
        """Boolean (T, C) fault-candidate matrix."""
        from preprocessing import rolling_median_subtract

        x = (
            rolling_median_subtract(signal, self.detrend_window)
            if self.detrend
            else signal
        )
        # MAD-based noise scale estimated from the detrended signal itself;
        # because faults are sparse, the MAD is dominated by healthy samples.
        mad = np.median(np.abs(x), axis=0, keepdims=True) + 1e-6  # (1, C)
        thresh = self.k * 1.4826 * mad  # (1, C)
        return np.abs(x) > thresh  # (T, C)

    # ------------------------------------------------------------------
    def score(self, signal: np.ndarray) -> np.ndarray:
        flags = self._flags(signal)
        return flags.sum(axis=1).astype(np.float32) / signal.shape[1]

    def predict(self, signal: np.ndarray) -> np.ndarray:
        flags = self._flags(signal)
        votes = flags.sum(axis=1) >= self.min_votes
        if self.min_duration <= 1:
            return votes.astype(np.int8)
        kernel = np.ones(self.min_duration, dtype=np.int32)
        running = np.convolve(votes.astype(np.int32), kernel, mode="same")
        return (running >= self.min_duration).astype(np.int8)


# =========================================================================
# 2. & 3. Feature-based detectors (IF, OC-SVM)
# =========================================================================
def _window_features(window: np.ndarray) -> np.ndarray:
    """Per-window feature vector.

    Input  : (L, C)
    Output : (9 * C,)
    """
    L, C = window.shape
    feats = []

    mean = window.mean(axis=0)
    std = window.std(axis=0) + 1e-6
    mn = window.min(axis=0)
    mx = window.max(axis=0)
    ptp = mx - mn
    sk = skew(window, axis=0, bias=False)
    kt = kurtosis(window, axis=0, bias=False)
    # Peaks above threshold (normalized by std)
    peak_count = ((window - mean) > 3.0 * std).sum(axis=0).astype(np.float32)
    # Energy of first differences (proxy for spike activity)
    diff_energy = np.sum(np.diff(window, axis=0) ** 2, axis=0)

    feats = np.concatenate([mean, std, mn, mx, ptp, sk, kt, peak_count, diff_energy])
    # Replace NaN/inf from degenerate windows
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_features_batch(windows: np.ndarray) -> np.ndarray:
    """Input (N, L, C) → output (N, 9 * C)."""
    return np.stack([_window_features(w) for w in windows], axis=0)


class _FeatureDetector:
    """Shared logic for IsolationForest / OneClassSVM."""

    model_cls = None
    default_params: dict = {}

    def __init__(
        self,
        window_size: int = WINDOW_SIZE,
        stride: int = WINDOW_STRIDE,
        normalize: bool = True,
        n_baseline: int = N_BASELINE_SAMPLES,
        **model_kwargs,
    ):
        self.window_size = window_size
        self.stride = stride
        self.normalize = normalize
        self.n_baseline = n_baseline
        params = {**self.default_params, **model_kwargs}
        self.model = self.model_cls(**params)

    # ------------------------------------------------------------------
    def _maybe_norm(self, signal: np.ndarray) -> np.ndarray:
        if self.normalize:
            return per_instance_zscore(signal, self.n_baseline)
        return signal

    def _make_windows(self, signal: np.ndarray) -> np.ndarray:
        T = signal.shape[0]
        if T < self.window_size:
            raise ValueError(f"recording too short for window_size={self.window_size}")
        n = (T - self.window_size) // self.stride + 1
        idx = np.arange(self.window_size)[None] + np.arange(n)[:, None] * self.stride
        return signal[idx]

    # ------------------------------------------------------------------
    def fit(self, healthy_recordings):
        """Fit on a list or array of healthy recordings."""
        feats = []
        for r in healthy_recordings:
            r = self._maybe_norm(r)
            w = self._make_windows(r)
            feats.append(extract_features_batch(w))
        X = np.concatenate(feats, axis=0)
        self.model.fit(X)
        return self

    def score(self, signal: np.ndarray) -> np.ndarray:
        """Window-level anomaly score. Higher = more anomalous."""
        signal = self._maybe_norm(signal)
        w = self._make_windows(signal)
        X = extract_features_batch(w)
        # Both sklearn models return higher = more normal; flip sign
        return -self.model.score_samples(X)

    def predict(self, signal: np.ndarray) -> np.ndarray:
        """Window-level binary labels."""
        signal = self._maybe_norm(signal)
        w = self._make_windows(signal)
        X = extract_features_batch(w)
        return (self.model.predict(X) == -1).astype(np.int8)


class IsolationForestDetector(_FeatureDetector):
    model_cls = IsolationForest
    default_params = dict(
        n_estimators=200,
        contamination="auto",
        random_state=0,
        n_jobs=-1,
    )


class OneClassSVMDetector(_FeatureDetector):
    model_cls = OneClassSVM
    default_params = dict(
        kernel="rbf",
        gamma="scale",
        nu=0.05,
    )


# =========================================================================
if __name__ == "__main__":
    from synthetic_data import FaultSynthesizer, FaultEvent

    synth = FaultSynthesizer(seed=0)
    healthy = [synth.generate_healthy(2000) for _ in range(20)]

    # Inject a representative point-spike fault for a clear demonstration.
    signal = synth.generate_healthy(2000)
    event = FaultEvent(
        start=1200,
        duration=20,
        center_sensor=5,
        width=2,
        amplitude=1200.0,
        fault_type="point",
    )
    fault_signal, fault_labels, _ = synth.inject(signal, event)

    # ---- Hampel voting (internal detrending handles drift) ----
    h = HampelVotingDetector(k=4.0, min_votes=1, min_duration=3)
    pred = h.predict(fault_signal)
    tp = int(((pred == 1) & (fault_labels == 1)).sum())
    fp = int(((pred == 1) & (fault_labels == 0)).sum())
    fn = int(((pred == 0) & (fault_labels == 1)).sum())
    tot = int(fault_labels.sum())
    print(f"Hampel: TP={tp}/{tot}, FP={fp}, FN={fn}")

    # ---- Isolation Forest ----
    isof = IsolationForestDetector()
    isof.fit(healthy)
    scores_healthy = np.concatenate([isof.score(r) for r in healthy])
    scores_fault = isof.score(fault_signal)
    print(
        f"IF scores: healthy mean={scores_healthy.mean():.3f}, "
        f"fault max={scores_fault.max():.3f} (higher = more anomalous)"
    )

    # ---- One-Class SVM ----
    ocsvm = OneClassSVMDetector()
    ocsvm.fit(healthy)
    scores_fault2 = ocsvm.score(fault_signal)
    print(
        f"OCSVM scores: healthy mean="
        f"{np.concatenate([ocsvm.score(r) for r in healthy]).mean():.3f}, "
        f"fault max={scores_fault2.max():.3f}"
    )
