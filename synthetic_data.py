"""
synthetic_data.py — Physics-informed synthetic data generator.

Generates recordings that look like your ESP32 + IR array data:
  - Per-sensor healthy baseline in [300, 800] following an Ornstein-Uhlenbeck
    process (noisy mean-reverting walk).
  - A slow environmental drift shared across all channels (sinusoid + Brownian).
  - Optional fault injection with configurable morphology, duration, width,
    amplitude, and location.

Exposes ground-truth labels at sample level and per-sensor level, so you can
evaluate detection, segmentation, and localization.

Quick start
-----------
>>> synth = FaultSynthesizer()
>>> signal, label_sample, label_sensor, meta = synth.generate(duration_ms=2000,
...                                                           inject_fault=True)
>>> signal.shape, label_sample.shape, label_sensor.shape
((2000, 11), (2000,), (2000, 11))
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from config import N_SENSORS, ADC_MAX, SynthConfig


FaultType = Literal["point", "line", "plateau", "oscillation", "step"]
FAULT_TYPES: tuple[FaultType, ...] = ("point", "line", "plateau", "oscillation", "step")


# --------------------------------------------------------------------------
# Primitive generators
# --------------------------------------------------------------------------
def _ou_process(
    length: int, mu: float, sigma: float, theta: float, rng: np.random.Generator
) -> np.ndarray:
    """Discrete Ornstein-Uhlenbeck: x_{t+1} = x_t + theta*(mu - x_t) + sigma*eps."""
    x = np.empty(length, dtype=np.float32)
    x[0] = mu
    eps = rng.normal(0.0, 1.0, size=length).astype(np.float32)
    for t in range(1, length):
        x[t] = x[t - 1] + theta * (mu - x[t - 1]) + sigma * eps[t]
    return x


def _environmental_drift(
    length: int,
    amp_max: float,
    freq_range: tuple[float, float],
    rng: np.random.Generator,
    sample_rate_hz: float = 1000.0,
) -> np.ndarray:
    """Low-frequency sinusoid plus Brownian motion, same across all channels."""
    amp = rng.uniform(0.0, amp_max)
    freq = rng.uniform(*freq_range)
    phase = rng.uniform(0.0, 2 * np.pi)
    t = np.arange(length, dtype=np.float32) / sample_rate_hz
    sinus = amp * np.sin(2 * np.pi * freq * t + phase)
    brownian = np.cumsum(rng.normal(0.0, 0.5, size=length)).astype(np.float32)
    # scale Brownian so amplitude is bounded
    brownian = brownian / (np.abs(brownian).max() + 1e-6) * amp_max * 0.3
    return sinus + brownian


def _spatial_falloff(
    center: int, width: int, n_sensors: int, rng: np.random.Generator
) -> np.ndarray:
    """Gaussian falloff across sensors centered at `center` with
    standard deviation ≈ width/2. Peak value is 1.0 at the center sensor."""
    sigma = max(0.5, width / 2.0)
    idx = np.arange(n_sensors, dtype=np.float32)
    falloff = np.exp(-0.5 * ((idx - center) / sigma) ** 2)
    # optional jitter so neighbouring sensors don't scale identically
    falloff *= rng.uniform(0.85, 1.0, size=n_sensors)
    return falloff


def _fault_temporal_profile(
    fault_type: FaultType, duration: int, rng: np.random.Generator
) -> np.ndarray:
    """Return a 1-D profile of length `duration` whose peak value is 1.0."""
    t = np.linspace(-1.0, 1.0, duration, dtype=np.float32)
    if fault_type == "point":
        # Narrow Gaussian bump
        return np.exp(-0.5 * (t / 0.3) ** 2)
    if fault_type == "line":
        # Triangular (linear ramp up and down)
        return 1.0 - np.abs(t)
    if fault_type == "plateau":
        # Flat top with soft edges
        edge = max(1, duration // 8)
        profile = np.ones(duration, dtype=np.float32)
        ramp = np.linspace(0, 1, edge, dtype=np.float32)
        profile[:edge] = ramp
        profile[-edge:] = ramp[::-1]
        return profile
    if fault_type == "step":
        # Step up, no recovery within the fault window
        return np.ones(duration, dtype=np.float32)
    if fault_type == "oscillation":
        # Damped sinusoid ringing around the baseline
        freq = rng.uniform(1.0, 5.0)
        return np.exp(-np.abs(t) * 2.0) * np.sin(2 * np.pi * freq * t)
    raise ValueError(f"unknown fault type: {fault_type}")


# --------------------------------------------------------------------------
# Main synthesizer
# --------------------------------------------------------------------------
@dataclass
class FaultEvent:
    start: int  # first sample of the fault
    duration: int  # samples
    center_sensor: int
    width: int  # number of adjacent sensors affected
    amplitude: float  # ADC units added on top of healthy baseline
    fault_type: FaultType


class FaultSynthesizer:
    def __init__(self, cfg: Optional[SynthConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or SynthConfig()
        self.rng = np.random.default_rng(seed if seed is not None else self.cfg.seed)

    # ------------ single recording ------------
    def generate_healthy(self, duration_ms: Optional[int] = None) -> np.ndarray:
        """Return a healthy recording of shape (T, n_sensors)."""
        cfg = self.cfg
        T = duration_ms if duration_ms is not None else cfg.duration_ms
        signal = np.zeros((T, N_SENSORS), dtype=np.float32)
        drift = _environmental_drift(
            T, cfg.drift_max_amp, cfg.drift_freq_range, self.rng
        )
        for s in range(N_SENSORS):
            mu = self.rng.uniform(*cfg.healthy_mu_range)
            signal[:, s] = _ou_process(
                T, mu, cfg.healthy_noise_std, cfg.ou_theta, self.rng
            )
            signal[:, s] += drift
        return np.clip(signal, 0, ADC_MAX)

    def sample_fault_event(self, T: int) -> FaultEvent:
        """Sample a random fault event that fits within duration T."""
        cfg = self.cfg
        dur_lo_ms, dur_hi_ms = cfg.fault_duration_ms_range
        duration = int(self.rng.uniform(dur_lo_ms, dur_hi_ms))
        duration = max(1, min(duration, T - 2))
        start = int(self.rng.integers(0, T - duration))
        width = int(
            self.rng.integers(cfg.fault_width_range[0], cfg.fault_width_range[1] + 1)
        )
        center = int(self.rng.integers(0, N_SENSORS))
        amplitude = float(self.rng.uniform(*cfg.fault_amp_range))
        fault_type = str(self.rng.choice(FAULT_TYPES))
        return FaultEvent(start, duration, center, width, amplitude, fault_type)

    def inject(
        self, signal: np.ndarray, event: FaultEvent
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply a FaultEvent to a signal. Returns (signal, label_sample, label_sensor)."""
        T, C = signal.shape
        signal = signal.copy()
        label_sample = np.zeros(T, dtype=np.int8)
        label_sensor = np.zeros((T, C), dtype=np.int8)

        profile = _fault_temporal_profile(event.fault_type, event.duration, self.rng)
        falloff = _spatial_falloff(event.center_sensor, event.width, C, self.rng)
        # outer product gives a (duration, C) delta map
        delta = np.outer(profile, falloff) * event.amplitude  # (D, C)

        end = event.start + event.duration
        signal[event.start : end] += delta

        # Ground-truth labels: affected samples × affected sensors
        label_sample[event.start : end] = 1
        affected_sensors = np.abs(falloff) > 0.2  # threshold
        label_sensor[event.start : end, affected_sensors] = 1

        signal = np.clip(signal, 0, ADC_MAX)
        return signal, label_sample, label_sensor

    def generate(
        self,
        duration_ms: Optional[int] = None,
        inject_fault: bool = True,
        n_faults: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[FaultEvent]]:
        """Generate a single recording with 0+ injected faults.

        Returns
        -------
        signal : (T, C) float32
        label_sample : (T,) int8 — 1 where any fault is active
        label_sensor : (T, C) int8 — 1 where that sensor is affected at that t
        events : list of FaultEvent metadata
        """
        signal = self.generate_healthy(duration_ms)
        T = signal.shape[0]
        label_sample = np.zeros(T, dtype=np.int8)
        label_sensor = np.zeros_like(signal, dtype=np.int8)
        events: list[FaultEvent] = []

        if not inject_fault:
            return signal, label_sample, label_sensor, events

        for _ in range(n_faults):
            event = self.sample_fault_event(T)
            signal, ls, lsen = self.inject(signal, event)
            label_sample = np.maximum(label_sample, ls)
            label_sensor = np.maximum(label_sensor, lsen)
            events.append(event)

        return signal, label_sample, label_sensor, events

    # ------------ dataset ------------
    def generate_dataset(
        self,
        n_recordings: int,
        duration_ms: Optional[int] = None,
        fault_fraction: float = 0.5,
    ):
        """Generate a list of recordings with per-recording ground truth.

        Returns
        -------
        signals : list of (T, C) arrays
        labels_sample : list of (T,) arrays
        labels_sensor : list of (T, C) arrays
        events_per_rec : list of lists of FaultEvent
        is_faulty : (n_recordings,) bool array
        """
        signals, ls, lsen, evs, is_faulty = [], [], [], [], []
        for _ in range(n_recordings):
            fault = self.rng.random() < fault_fraction
            s, a, b, e = self.generate(
                duration_ms=duration_ms,
                inject_fault=fault,
                n_faults=self.rng.integers(1, 3) if fault else 0,
            )
            signals.append(s)
            ls.append(a)
            lsen.append(b)
            evs.append(e)
            is_faulty.append(fault)
        return signals, ls, lsen, evs, np.asarray(is_faulty, dtype=bool)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    synth = FaultSynthesizer(seed=42)
    sig, ls, lsen, events = synth.generate(
        duration_ms=2000, inject_fault=True, n_faults=2
    )
    print(f"signal shape: {sig.shape}, dtype: {sig.dtype}")
    print(f"min/max ADC: {sig.min():.1f} / {sig.max():.1f}")
    print(f"fault-labeled samples: {int(ls.sum())}")
    for e in events:
        print(
            f"  event: type={e.fault_type:12s} t=[{e.start:4d}, {e.start + e.duration:4d}]"
            f" center_sensor={e.center_sensor:2d} width={e.width} amp={e.amplitude:6.1f}"
        )

    # Dataset smoke test
    sigs, *_, is_f = synth.generate_dataset(n_recordings=10, fault_fraction=0.5)
    print(f"\ngenerated {len(sigs)} recordings; faulty count = {int(is_f.sum())}")
