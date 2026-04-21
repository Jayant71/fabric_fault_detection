"""
train_and_evaluate.py — End-to-end pipeline that

1. Loads your real healthy CSV/XLS/XLSX recordings.
2. Optionally mixes in physics-informed synthetic healthy data.
3. Trains a TCN autoencoder on per-instance z-scored windows.
4. Calibrates a threshold on a held-out healthy validation set.
5. Evaluates the TCN-AE and three classical baselines on a test set.

Adapt the `HEALTHY_DIR`, `FAULTY_DIR` paths at the top to your data layout.
If no real data is provided, the script runs fully on synthetic data so you
can verify the pipeline works before connecting real recordings.

Usage
-----
$ python train_and_evaluate.py \
    --healthy_dir path/to/healthy_recordings \
    --faulty_dir  path/to/faulty_recordings \
      --epochs 30
"""

from __future__ import annotations
import argparse

import numpy as np
import torch

from config import (
    N_BASELINE_SAMPLES,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    TrainConfig,
    TCNConfig,
)
from data_utils import (
    load_recording,
    list_recording_files,
    make_windows,
    split_by_recording,
)
from preprocessing import per_instance_zscore
from augmentations import DEFAULT_PIPELINE
from synthetic_data import FaultSynthesizer

from tcn_autoencoder import (
    TCNAutoencoder,
    train_tcn_ae,
    reconstruction_error,
)
from classical_baselines import (
    HampelVotingDetector,
    IsolationForestDetector,
    OneClassSVMDetector,
)
from evaluate import (
    compute_all,
    format_metrics,
    find_threshold_for_fpr,
    per_sample_scores_to_labels,
)


# --------------------------------------------------------------------------
def load_or_generate(
    healthy_dir: str | None,
    faulty_dir: str | None,
    n_synth_healthy: int,
    n_synth_faulty: int,
    seed: int,
):
    """Load real recordings from disk, plus optionally generate synthetic ones.

    Returns
    -------
    healthy_recordings : list of (T, C) arrays
    faulty_recordings  : list of (T, C) arrays
    faulty_labels      : list of (T,) int8 arrays
    """
    healthy, faulty, faulty_labels = [], [], []

    if healthy_dir:
        paths = list_recording_files(healthy_dir)
        print(f"[real] loaded {len(paths)} healthy recordings from {healthy_dir}")
        healthy.extend(load_recording(p) for p in paths)

    if faulty_dir:
        paths = list_recording_files(faulty_dir)
        print(f"[real] loaded {len(paths)} faulty recordings from {faulty_dir}")
        for p in paths:
            faulty.append(load_recording(p))
            # We don't have per-sample labels for real data → stub with zeros.
            # Replace with real labels if you have them.
            faulty_labels.append(np.zeros(faulty[-1].shape[0], dtype=np.int8))

    if n_synth_healthy > 0 or n_synth_faulty > 0:
        synth = FaultSynthesizer(seed=seed)
        if n_synth_healthy > 0:
            print(f"[synth] generating {n_synth_healthy} healthy recordings")
            healthy.extend(synth.generate_healthy(2000) for _ in range(n_synth_healthy))
        if n_synth_faulty > 0:
            print(f"[synth] generating {n_synth_faulty} faulty recordings")
            for _ in range(n_synth_faulty):
                sig, lab, _, _ = synth.generate(2000, inject_fault=True, n_faults=1)
                faulty.append(sig)
                faulty_labels.append(lab)

    print(f"total healthy: {len(healthy)}, total faulty: {len(faulty)}")
    return healthy, faulty, faulty_labels


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--healthy_dir",
        default=None,
        help="Directory of healthy recordings (.csv/.xlsx/.xls).",
    )
    ap.add_argument(
        "--faulty_dir",
        default=None,
        help="Directory of faulty recordings (.csv/.xlsx/.xls).",
    )
    ap.add_argument(
        "--n_synth_healthy",
        type=int,
        default=100,
        help="Synthetic healthy recordings to add.",
    )
    ap.add_argument(
        "--n_synth_faulty",
        type=int,
        default=30,
        help="Synthetic faulty recordings to add (for eval).",
    )
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--target_fpr",
        type=float,
        default=0.01,
        help="Target false-positive rate for threshold calibration.",
    )
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ----------------- 1. Load data -----------------
    healthy, faulty, faulty_labels = load_or_generate(
        args.healthy_dir,
        args.faulty_dir,
        args.n_synth_healthy,
        args.n_synth_faulty,
        args.seed,
    )
    if len(healthy) < 5:
        raise RuntimeError(
            "Need at least 5 healthy recordings; got "
            f"{len(healthy)}. Use --n_synth_healthy to generate."
        )

    # Recording-level split of healthy data
    train_idx, val_idx, _ = split_by_recording(
        healthy, val_frac=0.2, test_frac=0.0, seed=args.seed
    )
    train_healthy = [healthy[i] for i in train_idx]
    val_healthy = [healthy[i] for i in val_idx]
    print(f"train healthy: {len(train_healthy)}, val healthy: {len(val_healthy)}")

    # ----------------- 2. Preprocess & window -----------------
    def to_windows(recs):
        wins = [
            make_windows(
                per_instance_zscore(r, N_BASELINE_SAMPLES), WINDOW_SIZE, WINDOW_STRIDE
            )
            for r in recs
        ]
        return np.concatenate(wins, axis=0)

    train_w = to_windows(train_healthy)
    val_w = to_windows(val_healthy)
    print(f"train windows: {train_w.shape}, val windows: {val_w.shape}")

    # ----------------- 3. Train TCN-AE -----------------
    print("\n=== Training TCN autoencoder ===")
    model = TCNAutoencoder(TCNConfig())
    tcfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    train_tcn_ae(model, train_w, val_w, augment=DEFAULT_PIPELINE, tcfg=tcfg)

    # ----------------- 4. Calibrate threshold on val healthy -----------------
    val_err_sample = reconstruction_error(model, val_w, reduction="sample")  # (N, L)
    threshold = find_threshold_for_fpr(val_err_sample.ravel(), args.target_fpr)
    print(f"calibrated threshold (target FPR={args.target_fpr}): {threshold:.5f}")

    # ----------------- 5. Evaluate baselines & TCN-AE on faulty set -----------------
    print("\n=== Fitting classical baselines on healthy data ===")
    hampel = HampelVotingDetector(min_votes=1, min_duration=3).fit(train_healthy)
    iforest = IsolationForestDetector().fit(train_healthy)
    ocsvm = OneClassSVMDetector().fit(train_healthy)

    # Calibrate IF/OC-SVM thresholds too (from val healthy window scores)
    if_val_scores = np.concatenate([iforest.score(r) for r in val_healthy])
    ocsvm_val_scores = np.concatenate([ocsvm.score(r) for r in val_healthy])
    if_thr = find_threshold_for_fpr(if_val_scores, args.target_fpr)
    oc_thr = find_threshold_for_fpr(ocsvm_val_scores, args.target_fpr)

    if not faulty:
        print("No faulty data to evaluate on. Done.")
        return

    print(f"\n=== Evaluating on {len(faulty)} faulty recordings ===")
    all_true, all_pred_tcn, all_pred_hamp = [], [], []
    all_pred_if, all_pred_oc = [], []
    all_scores_tcn = []

    for sig, lab in zip(faulty, faulty_labels):
        T = sig.shape[0]
        sig_z = per_instance_zscore(sig, N_BASELINE_SAMPLES)

        # TCN-AE
        w = make_windows(sig_z, WINDOW_SIZE, WINDOW_STRIDE)
        err = reconstruction_error(model, w, reduction="sample")  # (N, L)
        scores_samp, pred_tcn = per_sample_scores_to_labels(
            err,
            T,
            WINDOW_SIZE,
            WINDOW_STRIDE,
            threshold,
        )

        # Hampel
        pred_hamp = hampel.predict(sig_z)

        # IF / OC-SVM → window-level, broadcast to samples
        if_win = iforest.score(sig)
        oc_win = ocsvm.score(sig)
        n_win = len(if_win)
        if_sample = np.zeros(T, dtype=np.float32)
        oc_sample = np.zeros(T, dtype=np.float32)
        for i in range(n_win):
            s, e = i * WINDOW_STRIDE, i * WINDOW_STRIDE + WINDOW_SIZE
            if_sample[s:e] = np.maximum(if_sample[s:e], if_win[i])
            oc_sample[s:e] = np.maximum(oc_sample[s:e], oc_win[i])
        pred_if = (if_sample > if_thr).astype(np.int8)
        pred_oc = (oc_sample > oc_thr).astype(np.int8)

        all_true.append(lab)
        all_pred_tcn.append(pred_tcn)
        all_pred_hamp.append(pred_hamp)
        all_pred_if.append(pred_if)
        all_pred_oc.append(pred_oc)
        all_scores_tcn.append(scores_samp)

    y_true = np.concatenate(all_true)
    results = {
        "TCN-AE": (np.concatenate(all_pred_tcn), np.concatenate(all_scores_tcn)),
        "Hampel+vote": (np.concatenate(all_pred_hamp), None),
        "IsolationForest": (np.concatenate(all_pred_if), None),
        "One-Class SVM": (np.concatenate(all_pred_oc), None),
    }
    for name, (pred, scores) in results.items():
        print(f"\n--- {name} ---")
        m = compute_all(y_true, pred, scores)
        print(format_metrics(m))


if __name__ == "__main__":
    main()
