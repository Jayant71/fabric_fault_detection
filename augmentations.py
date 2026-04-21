"""
augmentations.py — Time-series augmentations for robustness training.

All functions operate on arrays of shape (L, C) (a single window) or
(B, L, C) (a batch of windows). They return arrays of the same shape.

Augmentations included
----------------------
- jitter                 additive Gaussian noise
- magnitude_warp         smooth per-channel scaling curve
- time_warp              smooth resampling of the time axis
- window_slice           take a random sub-window and resize back to L
- channel_dropout        zero a random sensor (simulate dead sensor)
- baseline_shift         add a constant or linear ramp (simulate env. change)
- mixup                  convex combination of two healthy windows
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


# --------------------------------------------------------------------------
def _as_batch(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """Ensure x has shape (B, L, C). Returns (batch, was_single)."""
    if x.ndim == 2:
        return x[None], True
    if x.ndim == 3:
        return x, False
    raise ValueError(f"expected (L, C) or (B, L, C), got {x.shape}")


def _unbatch(x: np.ndarray, was_single: bool) -> np.ndarray:
    return x[0] if was_single else x


# --------------------------------------------------------------------------
def jitter(x: np.ndarray, sigma: float = 0.05, rng=None) -> np.ndarray:
    """Add Gaussian noise. Assumes x is already normalized (std ~ 1)."""
    rng = np.random.default_rng(rng)
    return x + rng.normal(0.0, sigma, size=x.shape).astype(x.dtype)


# --------------------------------------------------------------------------
def magnitude_warp(
    x: np.ndarray, sigma: float = 0.2, knots: int = 4, rng=None
) -> np.ndarray:
    """Smoothly scale each channel by a per-time factor in [1 - sigma, 1 + sigma]."""
    rng = np.random.default_rng(rng)
    X, single = _as_batch(x)
    B, L, C = X.shape
    knot_x = np.linspace(0, L - 1, num=knots + 2)
    t = np.arange(L)
    out = np.empty_like(X)
    for b in range(B):
        for c in range(C):
            knot_y = rng.normal(1.0, sigma, size=knot_x.shape)
            spline = CubicSpline(knot_x, knot_y)
            out[b, :, c] = X[b, :, c] * spline(t)
    return _unbatch(out.astype(x.dtype), single)


# --------------------------------------------------------------------------
def time_warp(
    x: np.ndarray, sigma: float = 0.2, knots: int = 4, rng=None
) -> np.ndarray:
    """Resample the time axis through a smooth monotonic warp function."""
    rng = np.random.default_rng(rng)
    X, single = _as_batch(x)
    B, L, C = X.shape
    knot_x = np.linspace(0, L - 1, num=knots + 2)
    t = np.arange(L)
    out = np.empty_like(X)
    for b in range(B):
        knot_y = rng.normal(1.0, sigma, size=knot_x.shape)
        # Build a monotonic warp by integrating positive velocities
        cs = CubicSpline(knot_x, np.clip(knot_y, 0.1, None))
        velocity = cs(t)
        warp = np.cumsum(velocity)
        warp = (warp - warp[0]) / (warp[-1] - warp[0]) * (L - 1)
        for c in range(C):
            out[b, :, c] = np.interp(warp, t, X[b, :, c])
    return _unbatch(out.astype(x.dtype), single)


# --------------------------------------------------------------------------
def window_slice(x: np.ndarray, ratio: float = 0.9, rng=None) -> np.ndarray:
    """Crop a random sub-window of length L*ratio and resize back to L."""
    rng = np.random.default_rng(rng)
    X, single = _as_batch(x)
    B, L, C = X.shape
    L2 = max(2, int(L * ratio))
    out = np.empty_like(X)
    for b in range(B):
        start = rng.integers(0, L - L2 + 1)
        clip = X[b, start : start + L2]
        old_t = np.linspace(0, 1, L2)
        new_t = np.linspace(0, 1, L)
        for c in range(C):
            out[b, :, c] = np.interp(new_t, old_t, clip[:, c])
    return _unbatch(out.astype(x.dtype), single)


# --------------------------------------------------------------------------
def channel_dropout(
    x: np.ndarray, p: float = 0.1, fill: float = 0.0, rng=None
) -> np.ndarray:
    """Zero each channel independently with probability p (per window)."""
    rng = np.random.default_rng(rng)
    X, single = _as_batch(x)
    B, L, C = X.shape
    mask = rng.random((B, 1, C)) > p  # keep mask
    out = X * mask + (1.0 - mask) * fill
    return _unbatch(out.astype(x.dtype), single)


# --------------------------------------------------------------------------
def baseline_shift(
    x: np.ndarray, max_shift: float = 0.5, ramp: bool = True, rng=None
) -> np.ndarray:
    """Add a per-channel offset (and optionally a linear ramp) to simulate
    slow environmental change. Assumes normalized inputs so `max_shift` is in
    units of standard deviations."""
    rng = np.random.default_rng(rng)
    X, single = _as_batch(x)
    B, L, C = X.shape
    shift = rng.uniform(-max_shift, max_shift, size=(B, 1, C)).astype(X.dtype)
    out = X + shift
    if ramp:
        slope = rng.uniform(-max_shift, max_shift, size=(B, 1, C)).astype(X.dtype)
        ramp_vec = np.linspace(0, 1, L, dtype=X.dtype)[None, :, None]
        out = out + slope * ramp_vec
    return _unbatch(out, single)


# --------------------------------------------------------------------------
def mixup(x1: np.ndarray, x2: np.ndarray, alpha: float = 0.4, rng=None) -> np.ndarray:
    """Convex combination of two windows drawn from the healthy manifold."""
    rng = np.random.default_rng(rng)
    if x1.shape != x2.shape:
        raise ValueError("mixup inputs must have identical shape")
    lam = rng.beta(alpha, alpha)
    return (lam * x1 + (1.0 - lam) * x2).astype(x1.dtype)


# --------------------------------------------------------------------------
class AugmentPipeline:
    """Compose a randomized sequence of augmentations.

    Each entry is (name, probability, kwargs). On each call, each
    augmentation is applied with its probability, in order.
    """

    def __init__(self, steps, rng=None):
        self.steps = steps
        self.rng = np.random.default_rng(rng)
        self._fns = {
            "jitter": jitter,
            "magnitude_warp": magnitude_warp,
            "time_warp": time_warp,
            "window_slice": window_slice,
            "channel_dropout": channel_dropout,
            "baseline_shift": baseline_shift,
        }

    def __call__(self, x: np.ndarray) -> np.ndarray:
        for name, p, kwargs in self.steps:
            if self.rng.random() < p:
                x = self._fns[name](x, rng=self.rng, **kwargs)
        return x


# Sensible default pipeline for healthy windows in a one-class training setup
DEFAULT_PIPELINE = AugmentPipeline(
    [
        ("jitter", 0.8, {"sigma": 0.03}),
        ("magnitude_warp", 0.4, {"sigma": 0.15, "knots": 4}),
        ("time_warp", 0.3, {"sigma": 0.15, "knots": 4}),
        ("window_slice", 0.3, {"ratio": 0.9}),
        ("channel_dropout", 0.1, {"p": 0.1}),
        ("baseline_shift", 0.5, {"max_shift": 0.3}),
    ]
)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 11)).astype(np.float32)
    print("input shape:", x.shape)
    for name, fn, kw in [
        ("jitter", jitter, {"sigma": 0.05}),
        ("magnitude_warp", magnitude_warp, {"sigma": 0.2, "knots": 4}),
        ("time_warp", time_warp, {"sigma": 0.2, "knots": 4}),
        ("window_slice", window_slice, {"ratio": 0.9}),
        ("channel_dropout", channel_dropout, {"p": 0.2}),
        ("baseline_shift", baseline_shift, {"max_shift": 0.3}),
    ]:
        y = fn(x, **kw, rng=0)
        print(f"{name:16s} → {y.shape}   mean shift {(y - x).mean():+.3f}")
    y = DEFAULT_PIPELINE(x.copy())
    print("pipeline output shape:", y.shape)
