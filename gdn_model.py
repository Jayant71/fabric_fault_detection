"""
gdn_model.py — Simplified Graph Deviation Network for per-sensor fault
localization on a small (11-sensor) array.

Core idea (Deng & Hooi, AAAI 2021, simplified):
  - Learn an embedding vector v_i for each sensor.
  - Build a top-k directed graph where sensor i points to its k most similar
    neighbours under dot-product similarity of the embeddings.
  - For each sensor i, predict x_i(t) from the recent window of its neighbours
    using a shared MLP that consumes (neighbour_window || v_i || v_j).
  - Anomaly score at (t, i) is the per-sensor forecasting error.

This variant uses a convolutional encoder per neighbour window for efficiency
on 1 kHz data. Training data: healthy windows only.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import GDNConfig, TrainConfig


# --------------------------------------------------------------------------
class SensorEncoder(nn.Module):
    """Encode a short window of one sensor into a fixed-size vector."""

    def __init__(self, window: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, stride=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),  # (B, hidden)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) -> (B, 1, L)
        return self.net(x.unsqueeze(1))


class GDN(nn.Module):
    def __init__(self, cfg: GDNConfig = GDNConfig(), window: int = 50):
        super().__init__()
        self.cfg = cfg
        self.window = window
        self.embeddings = nn.Parameter(torch.randn(cfg.n_sensors, cfg.embed_dim) * 0.1)

        self.sensor_encoder = SensorEncoder(window, cfg.hidden_dim)

        # MLP that takes concat(enc_j, v_i, v_j) -> prediction for sensor i
        in_dim = cfg.hidden_dim + 2 * cfg.embed_dim
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, 2 * cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(2 * cfg.hidden_dim, cfg.horizon),
        )

    # ------------------------------------------------------------------
    def _get_topk_neighbors(self) -> torch.Tensor:
        """Return a (n_sensors, k) long tensor of neighbour indices."""
        k = self.cfg.top_k
        sim = (
            F.normalize(self.embeddings, dim=1) @ F.normalize(self.embeddings, dim=1).T
        )
        sim.fill_diagonal_(-1e9)  # exclude self
        return sim.topk(k, dim=1).indices  # (n_sensors, k)

    # ------------------------------------------------------------------
    def forward(self, x_window: torch.Tensor) -> torch.Tensor:
        """Predict each sensor's next `horizon` samples from its neighbours.

        Parameters
        ----------
        x_window : (B, window, n_sensors) tensor — the input window

        Returns
        -------
        pred : (B, n_sensors, horizon) tensor of predicted next values
        """
        B, L, N = x_window.shape
        assert L == self.window and N == self.cfg.n_sensors

        # Encode each sensor's window: (B, N, hidden)
        reshaped = x_window.permute(0, 2, 1).reshape(B * N, L)  # (B*N, L)
        enc = self.sensor_encoder(reshaped)  # (B*N, hidden)
        enc = enc.view(B, N, -1)  # (B, N, hidden)

        topk = self._get_topk_neighbors()  # (N, k)
        k = self.cfg.top_k
        # For each sensor i, gather its k neighbour encodings: (B, N, k, hidden)
        neigh_enc = enc[:, topk, :]  # (B, N, k, hidden)

        # Sensor embeddings broadcast: v_i (N, E) and v_j (N, k, E)
        v_i = (
            self.embeddings.unsqueeze(0).unsqueeze(2).expand(B, N, k, -1)
        )  # (B, N, k, E)
        v_j = self.embeddings[topk].unsqueeze(0).expand(B, -1, -1, -1)  # (B, N, k, E)

        feats = torch.cat([neigh_enc, v_i, v_j], dim=-1)  # (B, N, k, F)
        # Predict contribution from each neighbour, then aggregate (mean)
        preds = self.predictor(feats)  # (B, N, k, horizon)
        return preds.mean(dim=2)  # (B, N, horizon)


# --------------------------------------------------------------------------
# Dataset: predict next `horizon` samples from a window
# --------------------------------------------------------------------------
class GDNDataset(Dataset):
    def __init__(self, recordings, window: int, horizon: int, stride: int = 1):
        self.x, self.y = [], []
        for r in recordings:
            T, N = r.shape
            for start in range(0, T - window - horizon, stride):
                self.x.append(r[start : start + window])
                self.y.append(r[start + window : start + window + horizon])
        self.x = np.stack(self.x).astype(np.float32)  # (M, window, N)
        self.y = np.stack(self.y).astype(np.float32)  # (M, horizon, N)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])


# --------------------------------------------------------------------------
def train_gdn(
    model: GDN,
    train_recordings,
    val_recordings=None,
    tcfg: TrainConfig = TrainConfig(),
    stride: int = 4,
    verbose: bool = True,
) -> dict:
    device = torch.device(tcfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
    )

    train_ds = GDNDataset(train_recordings, model.window, model.cfg.horizon, stride)
    train_ld = DataLoader(train_ds, batch_size=tcfg.batch_size, shuffle=True)
    val_ld = None
    if val_recordings:
        val_ds = GDNDataset(val_recordings, model.window, model.cfg.horizon, stride)
        val_ld = DataLoader(val_ds, batch_size=tcfg.batch_size, shuffle=False)

    hist = {"train_mse": [], "val_mse": []}
    for epoch in range(tcfg.epochs):
        model.train()
        running, n = 0.0, 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)  # y: (B, H, N)
            pred = model(x)  # (B, N, H)
            loss = F.mse_loss(pred.permute(0, 2, 1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
            n += x.size(0)
        tr = running / max(1, n)

        val = float("nan")
        if val_ld:
            model.eval()
            running, n = 0.0, 0
            with torch.no_grad():
                for x, y in val_ld:
                    x, y = x.to(device), y.to(device)
                    pred = model(x)
                    running += F.mse_loss(
                        pred.permute(0, 2, 1), y, reduction="sum"
                    ).item()
                    n += y.numel()
            val = running / max(1, n)
        hist["train_mse"].append(tr)
        hist["val_mse"].append(val)
        if verbose:
            print(f"epoch {epoch + 1:3d}/{tcfg.epochs}  train={tr:.5f}  val={val:.5f}")
    return hist


# --------------------------------------------------------------------------
@torch.no_grad()
def per_sensor_anomaly_score(
    model: GDN,
    recording: np.ndarray,
    device: str | None = None,
    stride: int = 1,
) -> np.ndarray:
    """Return a (T_effective, n_sensors) array of per-sensor forecasting errors.

    T_effective = T - window - horizon + 1 (after the initial warm-up).
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval().to(device)
    w, h = model.window, model.cfg.horizon
    T, N = recording.shape
    xs, ys = [], []
    for t in range(0, T - w - h + 1, stride):
        xs.append(recording[t : t + w])
        ys.append(recording[t + w : t + w + h])
    xs = torch.from_numpy(np.stack(xs)).float().to(device)
    ys = torch.from_numpy(np.stack(ys)).float().to(device)
    preds = model(xs).permute(0, 2, 1)  # (M, H, N)
    err = (preds - ys).pow(2).mean(dim=1)  # (M, N)
    return err.cpu().numpy()


# --------------------------------------------------------------------------
if __name__ == "__main__":
    from synthetic_data import FaultSynthesizer
    from preprocessing import per_instance_zscore

    synth = FaultSynthesizer(seed=0)
    healthy = [per_instance_zscore(synth.generate_healthy(2000), 50) for _ in range(40)]
    faulty_sig, faulty_lab = synth.generate(2000, inject_fault=True, n_faults=1)[:2]
    faulty = per_instance_zscore(faulty_sig, 50)

    model = GDN(window=50)
    print("params:", sum(p.numel() for p in model.parameters()))
    train_gdn(model, healthy[:35], healthy[35:], tcfg=TrainConfig(epochs=3), stride=4)

    scores = per_sensor_anomaly_score(model, faulty, stride=1)
    print("per-sensor anomaly score shape:", scores.shape)
    print("max score per sensor:", scores.max(axis=0).round(3))
