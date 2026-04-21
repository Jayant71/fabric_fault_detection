"""
preprocessing.py — Drift handling and normalization.

All functions work on arrays of shape (T, C) for a single recording, or on
batches of shape (B, L, C) for already-windowed data. The PyTorch RevIN module
operates on tensors of shape (B, L, C).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

import torch
import torch.nn as nn

from config import (
    N_BASELINE_SAMPLES,
    HAMPEL_WINDOW,
    HAMPEL_K,
    ROLLING_MEDIAN_WINDOW,
)

EPS = 1e-6


# --------------------------------------------------------------------------
# 1. Per-instance z-score from the first N baseline samples
# --------------------------------------------------------------------------
def per_instance_zscore(
    x: np.ndarray, n_baseline: int = N_BASELINE_SAMPLES
) -> np.ndarray:
    """Normalize each channel of a single recording using the first n_baseline
    samples as reference. Works on (T, C) or (B, L, C)."""
    if x.ndim == 2:
        mu = x[:n_baseline].mean(axis=0, keepdims=True)
        sd = x[:n_baseline].std(axis=0, keepdims=True) + EPS
        return (x - mu) / sd
    elif x.ndim == 3:
        mu = x[:, :n_baseline].mean(axis=1, keepdims=True)
        sd = x[:, :n_baseline].std(axis=1, keepdims=True) + EPS
        return (x - mu) / sd
    raise ValueError(f"expected 2-D or 3-D array, got {x.shape}")


# --------------------------------------------------------------------------
# 2. Rolling-median subtraction (slow-drift removal)
# --------------------------------------------------------------------------
def rolling_median_subtract(
    x: np.ndarray, window: int = ROLLING_MEDIAN_WINDOW
) -> np.ndarray:
    """Subtract a long rolling-median baseline from each channel.

    Uses scipy.ndimage.median_filter with `mode='nearest'` for edge handling.
    """
    if x.ndim != 2:
        raise ValueError(f"expected (T, C), got {x.shape}")
    T, C = x.shape
    if window % 2 == 0:
        window += 1  # odd windows only
    out = np.empty_like(x)
    for c in range(C):
        baseline = median_filter(x[:, c], size=window, mode="nearest")
        out[:, c] = x[:, c] - baseline
    return out


# --------------------------------------------------------------------------
# 3. Hampel filter (returns per-sample anomaly flags and a cleaned signal)
# --------------------------------------------------------------------------
def hampel(
    x: np.ndarray,
    window: int = HAMPEL_WINDOW,
    k: float = HAMPEL_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel Hampel filter.

    Parameters
    ----------
    x : (T, C) array
    window : odd rolling window length in samples
    k : threshold in MADs

    Returns
    -------
    flags : (T, C) boolean array — True where a sample is an outlier
    cleaned : (T, C) array where outliers are replaced by the rolling median
    """
    if x.ndim != 2:
        raise ValueError(f"expected (T, C), got {x.shape}")
    if window % 2 == 0:
        window += 1

    T, C = x.shape
    flags = np.zeros_like(x, dtype=bool)
    cleaned = x.copy()
    scale = 1.4826  # Gaussian MAD scaling

    for c in range(C):
        med = median_filter(x[:, c], size=window, mode="nearest")
        abs_dev = np.abs(x[:, c] - med)
        mad = median_filter(abs_dev, size=window, mode="nearest")
        thresh = k * scale * mad
        is_out = abs_dev > np.maximum(thresh, EPS)
        flags[:, c] = is_out
        cleaned[is_out, c] = med[is_out]
    return flags, cleaned


# --------------------------------------------------------------------------
# 4. RevIN module (PyTorch) — Reversible Instance Normalization
# --------------------------------------------------------------------------
class RevIN(nn.Module):
    """Reversible Instance Normalization (Kim et al., ICLR 2022).

    Call `forward(x, mode='norm')` on the encoder input and
    `forward(y, mode='denorm')` on the decoder output to undo normalization.
    Input/output shape: (B, L, C).
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        self._mean = None
        self._stdev = None

    def _get_statistics(self, x: torch.Tensor) -> None:
        # x: (B, L, C) → stats over L
        self._mean = x.mean(dim=1, keepdim=True).detach()
        self._stdev = torch.sqrt(
            x.var(dim=1, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "norm":
            self._get_statistics(x)
            x = (x - self._mean) / self._stdev
            if self.affine:
                x = x * self.weight + self.bias
            return x
        elif mode == "denorm":
            if self._mean is None:
                raise RuntimeError("Call forward(x, 'norm') before 'denorm'.")
            if self.affine:
                x = (x - self.bias) / (self.weight + self.eps)
            x = x * self._stdev + self._mean
            return x
        else:
            raise ValueError(f"mode must be 'norm' or 'denorm', got {mode!r}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.integers(300, 800, size=(2000, 11)).astype(np.float32)
    x[500:510, 5] += 1500  # inject a fake fault

    z = per_instance_zscore(x, 50)
    flags, cleaned = hampel(x)
    subtracted = rolling_median_subtract(x)

    print(
        "z-score shape:",
        z.shape,
        "mean/std (first 50):",
        z[:50].mean().round(3),
        z[:50].std().round(3),
    )
    print("Hampel flagged samples:", int(flags.sum()), "(expected ~10 on sensor 5)")
    print(
        "rolling-median-subtracted stats:",
        subtracted.mean().round(3),
        subtracted.std().round(3),
    )

    # RevIN quick test
    t = torch.from_numpy(x[None]).float()  # (1, T, C)
    rev = RevIN(num_features=11)
    norm = rev(t, "norm")
    denorm = rev(norm, "denorm")
    print("RevIN round-trip max error:", (t - denorm).abs().max().item())
