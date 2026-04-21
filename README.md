# Fabric Fault Detection — Code

Reference implementation of the methods described in the research report
("Fault Detection in Fabrics via IR Sensor Arrays"). The code is organized as
a set of focused modules that can be imported independently or composed
through the provided driver script.

## File layout

| File | Purpose |
| ------ | ------- |
| `config.py` | Central hyperparameters (sensor count, window size, model configs). |
| `data_utils.py` | Load headerless CSV/XLS/XLSX recordings, build sliding windows. |
| `preprocessing.py` | Per-instance z-score, rolling-median subtraction, Hampel filter, RevIN module. |
| `augmentations.py` | Jitter, magnitude/time warp, window slice, channel dropout, baseline shift, mixup. |
| `synthetic_data.py` | Physics-informed fault synthesizer (healthy OU process + drift + fault injection). |
| `classical_baselines.py` | Hampel-voting, Isolation Forest, One-Class SVM detectors. |
| `tcn_autoencoder.py` | **Primary DL model** — dilated causal TCN autoencoder + training. |
| `lstm_autoencoder.py` | LSTM encoder–decoder autoencoder (comparison baseline). |
| `gdn_model.py` | Simplified Graph Deviation Network — per-sensor anomaly localization. |
| `evaluate.py` | Precision/recall/F1, point-adjusted F1, AUC-PR, latency, FA/hour. |
| `train_and_evaluate.py` | End-to-end driver: load → preprocess → train → calibrate → evaluate. |

## Data format expected

- One CSV or Excel file (`.csv`, `.xlsx`, `.xls`) per recording, **no header row**.
- 11 columns (one per IR sensor).
- Rows are 1 kHz samples; integer values in `[0, 4095]` (12-bit ADC).
- Put healthy recordings in one directory, faulty recordings in another.

If you have per-sample fault labels for the real faulty recordings, replace
the stub `np.zeros(...)` in `load_or_generate()` inside `train_and_evaluate.py`
with your label loader.

## Install

```bash
pip install -r requirements.txt
```

## Smoke test (synthetic only — no real data needed)

Every module has a `__main__` block that runs a small self-test:

```bash
python data_utils.py
python preprocessing.py
python augmentations.py
python synthetic_data.py
python classical_baselines.py
python tcn_autoencoder.py            # 5-epoch demo on synthetic data
python lstm_autoencoder.py
python gdn_model.py
python evaluate.py
```

## Full pipeline on synthetic data

```bash
python train_and_evaluate.py --n_synth_healthy 150 --n_synth_faulty 40 --epochs 20

python3 train_and_evaluate.py --healthy_dir "datasets/faultfree data" --faulty_dir "datasets/faultydata" --n_synth_healthy 100 --n_synth_faulty 0 --epochs 30 --batch_size 64 --target_fpr 0.01
```

## Full pipeline on real data

```bash
python train_and_evaluate.py \
  --healthy_dir /path/to/healthy_recordings \
  --faulty_dir  /path/to/faulty_recordings \
    --n_synth_healthy 100 \
    --n_synth_faulty  0 \
    --epochs 30 \
    --batch_size 64 \
    --target_fpr 0.01
```

Set `--n_synth_healthy 0 --n_synth_faulty 0` to disable synthetic data entirely.

## Recommended starting workflow

1. Run the smoke tests to confirm your environment is correct.
2. Run the full pipeline on synthetic data only — this validates metric
   numbers you should expect.
3. Swap in your real healthy recordings (keep synthetic turned on for now).
4. Add real faulty recordings with per-sample labels for true evaluation.
5. Run the ablations from Section 7 of the report by varying one axis at a
   time (preprocessing choice, window size, channel subset, synthetic-data
   ratio, etc.).

## Notes on runtime

- On a single recent NVIDIA GPU, TCN-AE trains in roughly 1–2 minutes per
  epoch per 10k windows.
- The GDN model is small (~50k parameters) and trains comparably fast.
- All models fall back to CPU if CUDA is unavailable; the smoke tests
  complete in under a minute on CPU.

## Extending

- **Ablation A1 (preprocessing)**: in `train_and_evaluate.py`, replace
  `per_instance_zscore(r, N_BASELINE_SAMPLES)` with `r` (raw), a global
  z-score, `rolling_median_subtract(r)`, or insert a `RevIN` module inside
  the TCN model.
- **Ablation A3 (channel subset)**: slice `r[:, selected_channels]` before
  windowing and adjust `N_SENSORS` / model configs accordingly.
- **Ablation A5 (synthetic-data ratio)**: vary `--n_synth_healthy` against a
  fixed count of real recordings and plot AUC-PR.
