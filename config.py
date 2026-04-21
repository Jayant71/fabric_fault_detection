"""
config.py — Central configuration for the fabric fault detection pipeline.

Edit values here once; every module imports from this file.
"""

from dataclasses import dataclass
from typing import Tuple


# ----------------------------- Hardware -----------------------------
N_SENSORS: int = 11  # columns in the CSV (one per IR sensor)
SAMPLE_PERIOD_MS: float = 1.0  # ESP32 sampling period
SAMPLE_RATE_HZ: float = 1000.0  # derived
ADC_MAX: int = 4095  # 12-bit ADC upper limit
HEALTHY_RANGE: Tuple[int, int] = (300, 800)  # typical healthy band


# ----------------------------- Preprocessing -----------------------------
N_BASELINE_SAMPLES: int = 50  # first N samples used as baseline (50 ms)
HAMPEL_WINDOW: int = 21  # rolling window for Hampel filter (odd)
HAMPEL_K: float = 4.0  # threshold in MADs
ROLLING_MEDIAN_WINDOW: int = 301  # long window for drift removal (odd)


# ----------------------------- Windowing -----------------------------
WINDOW_SIZE: int = 200  # 200 ms at 1 kHz
WINDOW_STRIDE: int = 50  # 75% overlap


# ----------------------------- Training -----------------------------
@dataclass
class TrainConfig:
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-5
    device: str = "cuda"  # will fall back to CPU if unavailable
    num_workers: int = 0
    seed: int = 42
    val_frac: float = 0.15


# ----------------------------- TCN -----------------------------
@dataclass
class TCNConfig:
    in_channels: int = N_SENSORS
    hidden_channels: int = 32
    kernel_size: int = 5
    dilations: tuple = (1, 2, 4, 8, 16)
    dropout: float = 0.1


# ----------------------------- LSTM -----------------------------
@dataclass
class LSTMConfig:
    in_channels: int = N_SENSORS
    hidden_size: int = 96
    num_layers: int = 2
    dropout: float = 0.1
    latent_size: int = 64


# ----------------------------- GDN -----------------------------
@dataclass
class GDNConfig:
    n_sensors: int = N_SENSORS
    embed_dim: int = 24
    top_k: int = 3  # top-k neighbour graph
    hidden_dim: int = 64
    horizon: int = 1  # one-step prediction


# ----------------------------- Synthetic data -----------------------------
@dataclass
class SynthConfig:
    duration_ms: int = 2000  # 2 s recordings (like yours)
    healthy_mu_range: Tuple[int, int] = (400, 700)
    healthy_noise_std: float = 15.0
    ou_theta: float = 0.02  # mean-reversion strength
    drift_max_amp: float = 80.0
    drift_freq_range: Tuple[float, float] = (0.01, 0.5)  # Hz
    fault_amp_range: Tuple[float, float] = (300.0, 2000.0)
    fault_duration_ms_range: Tuple[float, float] = (1.0, 50.0)
    fault_width_range: Tuple[int, int] = (1, 4)  # sensors affected
    fault_prob_per_recording: float = 0.5  # share of faulty recordings
    seed: int = 0
