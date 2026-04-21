"""
lstm_autoencoder.py — Encoder-decoder LSTM autoencoder.

Encoder reads the window left-to-right and outputs a latent vector taken from
the last hidden state. The decoder then auto-reconstructs the full window,
reading from the latent repeated at each timestep.

Trained on healthy windows only with MSE. Scoring is per-sample reconstruction
error, identical interface to tcn_autoencoder.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import LSTMConfig, TrainConfig
from tcn_autoencoder import WindowDataset


# --------------------------------------------------------------------------
class LSTMAutoencoder(nn.Module):
    def __init__(self, cfg: LSTMConfig = LSTMConfig()):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.LSTM(
            input_size=cfg.in_channels,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.to_latent = nn.Linear(cfg.hidden_size, cfg.latent_size)
        self.from_latent = nn.Linear(cfg.latent_size, cfg.hidden_size)

        self.decoder = nn.LSTM(
            input_size=cfg.hidden_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.out = nn.Linear(cfg.hidden_size, cfg.in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, C) -> (B, L, C)"""
        B, L, C = x.shape
        _, (h, _) = self.encoder(x)  # h: (num_layers, B, H)
        latent = self.to_latent(h[-1])  # (B, latent)
        repeated = self.from_latent(latent).unsqueeze(1).expand(B, L, -1)
        y, _ = self.decoder(repeated)
        return self.out(y)


# --------------------------------------------------------------------------
def train_lstm_ae(
    model: LSTMAutoencoder,
    train_windows: np.ndarray,
    val_windows: np.ndarray | None = None,
    augment=None,
    tcfg: TrainConfig = TrainConfig(),
    verbose: bool = True,
) -> dict:
    device = torch.device(tcfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
    )

    train_ds = WindowDataset(train_windows, augment=augment)
    train_ld = DataLoader(
        train_ds, batch_size=tcfg.batch_size, shuffle=True, num_workers=tcfg.num_workers
    )
    val_ld = None
    if val_windows is not None and len(val_windows) > 0:
        val_ds = WindowDataset(val_windows, augment=None)
        val_ld = DataLoader(val_ds, batch_size=tcfg.batch_size, shuffle=False)

    hist = {"train_mse": [], "val_mse": []}
    for epoch in range(tcfg.epochs):
        model.train()
        running, n = 0.0, 0
        for x in train_ld:
            x = x.to(device)
            y = model(x)
            loss = F.mse_loss(y, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
            n += x.size(0)
        tr = running / max(1, n)

        val = float("nan")
        if val_ld is not None:
            model.eval()
            running, n = 0.0, 0
            with torch.no_grad():
                for x in val_ld:
                    x = x.to(device)
                    y = model(x)
                    running += F.mse_loss(y, x, reduction="sum").item()
                    n += x.numel()
            val = running / max(1, n)
        hist["train_mse"].append(tr)
        hist["val_mse"].append(val)
        if verbose:
            print(
                f"epoch {epoch + 1:3d}/{tcfg.epochs}  train_mse={tr:.5f}  val_mse={val:.5f}"
            )
    return hist


@torch.no_grad()
def reconstruction_error(
    model: LSTMAutoencoder,
    windows: np.ndarray,
    device: str | None = None,
    batch_size: int = 64,
    reduction: str = "sample",
) -> np.ndarray:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval().to(device)
    outs = []
    for i in range(0, len(windows), batch_size):
        b = torch.from_numpy(windows[i : i + batch_size]).float().to(device)
        y = model(b)
        err = (y - b).pow(2).mean(dim=-1)
        outs.append(err.cpu().numpy())
    e = np.concatenate(outs, axis=0)
    return e.mean(axis=1) if reduction == "window" else e


# --------------------------------------------------------------------------
if __name__ == "__main__":
    from synthetic_data import FaultSynthesizer
    from preprocessing import per_instance_zscore
    from data_utils import make_windows

    synth = FaultSynthesizer(seed=0)
    healthy = [synth.generate_healthy(2000) for _ in range(60)]
    train_w = np.concatenate(
        [make_windows(per_instance_zscore(r, 50), 200, 50) for r in healthy[:50]],
        axis=0,
    )
    val_w = np.concatenate(
        [make_windows(per_instance_zscore(r, 50), 200, 50) for r in healthy[50:]],
        axis=0,
    )

    model = LSTMAutoencoder()
    print("params:", sum(p.numel() for p in model.parameters()))
    train_lstm_ae(model, train_w, val_w, tcfg=TrainConfig(epochs=3))
