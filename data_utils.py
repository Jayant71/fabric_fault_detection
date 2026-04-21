"""
data_utils.py — Load headerless CSV/XLSX recordings of shape (T, 11) and build sliding windows.

Expected data layout
--------------------
- One CSV/XLS/XLSX file per recording (or a directory of them).
- No header row.
- 11 columns, one per IR sensor.
- Each cell is a 12-bit ADC integer in [0, 4095].
- Rows are samples at 1 kHz.

Usage
-----
>>> signals = load_recording("recording_001.xlsx")   # shape (T, 11)
>>> windows = make_windows(signals, 200, 50)         # shape (N, 200, 11)
"""

from __future__ import annotations
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from config import N_SENSORS, WINDOW_SIZE, WINDOW_STRIDE


# --------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


def load_recording(path: str | Path, dtype=np.float32) -> np.ndarray:
    """Load a single headerless CSV/XLS/XLSX recording.

    Returns an array of shape (T, N_SENSORS). Raises if column count mismatches.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        arr = pd.read_csv(p, header=None).values.astype(dtype)
    elif suffix in {".xlsx", ".xls"}:
        arr = pd.read_excel(p, header=None).values.astype(dtype)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Expected one of: {SUPPORTED_EXTENSIONS}"
        )

    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D recording table, got shape {arr.shape}")
    if arr.shape[1] != N_SENSORS:
        raise ValueError(
            f"{path}: expected {N_SENSORS} sensor columns, got {arr.shape[1]}"
        )
    return arr


def load_csv(path: str | Path, dtype=np.float32) -> np.ndarray:
    """Backward-compatible alias for loading a single recording."""
    return load_recording(path, dtype=dtype)


def load_recordings(paths: Sequence[str | Path]) -> list[np.ndarray]:
    """Load a list of recordings. Order preserved."""
    return [load_recording(p) for p in paths]


def list_recording_files(directory: str | Path) -> list[Path]:
    """Return a sorted list of CSV/XLS/XLSX files in a directory."""
    d = Path(directory)
    return sorted(
        p
        for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def list_csvs(directory: str | Path) -> list[Path]:
    """Backward-compatible alias for listing recording files."""
    return list_recording_files(directory)


# --------------------------------------------------------------------------
def make_windows(
    signal: np.ndarray,
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> np.ndarray:
    """Slide a window over a single recording.

    Parameters
    ----------
    signal : (T, C) array
    window_size : length of each window (samples, equals milliseconds at 1 kHz)
    stride : step between consecutive windows

    Returns
    -------
    windows : (N, window_size, C) array, contiguous copy
    """
    if signal.ndim != 2:
        raise ValueError(f"expected (T, C), got {signal.shape}")
    T, C = signal.shape
    if T < window_size:
        raise ValueError(f"recording too short: T={T} < window_size={window_size}")

    n = (T - window_size) // stride + 1
    # stride_tricks gives a view; we copy for safe downstream mutation
    idx = np.arange(window_size)[None, :] + np.arange(n)[:, None] * stride  # (N, L)
    return signal[idx].copy()  # (N, L, C)


def windows_from_recordings(
    recordings: Sequence[np.ndarray],
    window_size: int = WINDOW_SIZE,
    stride: int = WINDOW_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate windows from multiple recordings and return a recording-id
    array the same length as the window batch (useful for recording-level
    train/test splits)."""
    all_windows, rec_ids = [], []
    for i, r in enumerate(recordings):
        w = make_windows(r, window_size, stride)
        all_windows.append(w)
        rec_ids.append(np.full(len(w), i, dtype=np.int32))
    X = np.concatenate(all_windows, axis=0)
    ids = np.concatenate(rec_ids, axis=0)
    return X, ids


# --------------------------------------------------------------------------
def split_by_recording(
    recordings: Sequence[np.ndarray],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Return index lists for train/val/test splits, where each recording
    belongs entirely to one split (no window-level leakage)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(recordings))
    rng.shuffle(idx)
    n = len(idx)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    test = idx[:n_test].tolist()
    val = idx[n_test : n_test + n_val].tolist()
    train = idx[n_test + n_val :].tolist()
    return train, val, test


# --------------------------------------------------------------------------
if __name__ == "__main__":
    # Quick self-test with a fake recording
    dummy = np.random.randint(300, 800, size=(2000, N_SENSORS)).astype(np.float32)
    w = make_windows(dummy, 200, 50)
    print("windows shape:", w.shape)  # (37, 200, 11)
