"""
tcn_autoencoder.py — Temporal Convolutional Network autoencoder.

Trained in a one-class setup on healthy windows only; anomaly score at
inference is per-sample reconstruction MSE.

Architecture
------------
Encoder : stack of dilated causal 1-D conv blocks with exponentially
          increasing dilation (1, 2, 4, 8, 16).
Decoder : mirrored stack of non-causal 1-D convs with the same dilation
          schedule.
Residual connections + weight norm + GELU + small dropout.
Each block preserves sequence length so the autoencoder is length-agnostic.

Input shape  : (B, L, C)  — handled internally by transposing to (B, C, L)
Output shape : (B, L, C)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import TCNConfig, TrainConfig

# Handle both old and new weight_norm APIs across PyTorch versions
try:
    from torch.nn.utils.parametrizations import weight_norm as _weight_norm
except ImportError:  # pragma: no cover
    from torch.nn.utils import weight_norm as _weight_norm


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
class Chomp1d(nn.Module):
    """Remove trailing padding so causal convolutions stay causal."""

    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = chomp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., : -self.chomp].contiguous() if self.chomp > 0 else x


class CausalConvBlock(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float
    ):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = _weight_norm(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        )
        self.chomp1 = Chomp1d(pad)
        self.conv2 = _weight_norm(
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        )
        self.chomp2 = Chomp1d(pad)
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.chomp1(self.conv1(x))
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.chomp2(self.conv2(h))
        h = F.gelu(h)
        h = self.dropout(h)
        return F.gelu(h + self.residual(x))


class NonCausalConvBlock(nn.Module):
    """Decoder block — symmetric padding so output length == input length."""

    def __init__(
        self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float
    ):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        if (kernel_size - 1) * dilation % 2:
            pad_left = pad
            pad_right = pad + 1
            self.asym_pad = (pad_left, pad_right)
        else:
            self.asym_pad = None
        self.conv1 = _weight_norm(
            nn.Conv1d(
                in_ch,
                out_ch,
                kernel_size,
                padding=pad if self.asym_pad is None else 0,
                dilation=dilation,
            )
        )
        self.conv2 = _weight_norm(
            nn.Conv1d(
                out_ch,
                out_ch,
                kernel_size,
                padding=pad if self.asym_pad is None else 0,
                dilation=dilation,
            )
        )
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def _pad(self, x):
        return F.pad(x, self.asym_pad) if self.asym_pad else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self._pad(x))
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.conv2(self._pad(h))
        h = F.gelu(h)
        h = self.dropout(h)
        return F.gelu(h + self.residual(x))


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class TCNAutoencoder(nn.Module):
    def __init__(self, cfg: TCNConfig = TCNConfig()):
        super().__init__()
        self.cfg = cfg
        in_ch = cfg.in_channels
        hid = cfg.hidden_channels
        k = cfg.kernel_size
        p = cfg.dropout

        # Encoder: in_ch -> hid and then dilated blocks
        enc = [CausalConvBlock(in_ch, hid, k, dilation=1, dropout=p)]
        for d in cfg.dilations:
            enc.append(CausalConvBlock(hid, hid, k, dilation=d, dropout=p))
        self.encoder = nn.Sequential(*enc)

        # Decoder: reverse dilation schedule, non-causal
        dec = []
        for d in reversed(cfg.dilations):
            dec.append(NonCausalConvBlock(hid, hid, k, dilation=d, dropout=p))
        dec.append(nn.Conv1d(hid, in_ch, 1))  # output projection
        self.decoder = nn.Sequential(*dec)

    # Accepts (B, L, C) and returns (B, L, C)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x.transpose(1, 2))  # (B, hid, L)
        y = self.decoder(z)  # (B, C, L)
        return y.transpose(1, 2)  # (B, L, C)


# --------------------------------------------------------------------------
# Dataset wrapper
# --------------------------------------------------------------------------
class WindowDataset(Dataset):
    """Wraps a (N, L, C) numpy array; optionally applies an augment callable."""

    def __init__(self, windows: np.ndarray, augment=None):
        self.x = windows.astype(np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i: int):
        w = self.x[i]
        if self.augment is not None:
            w = self.augment(w.copy())
        return torch.from_numpy(w)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train_tcn_ae(
    model: TCNAutoencoder,
    train_windows: np.ndarray,
    val_windows: np.ndarray | None = None,
    augment=None,
    tcfg: TrainConfig = TrainConfig(),
    verbose: bool = True,
) -> dict:
    """Train the autoencoder on healthy windows. Returns a history dict."""
    device = torch.device(tcfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
    )

    train_ds = WindowDataset(train_windows, augment=augment)
    train_ld = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=tcfg.num_workers,
        drop_last=False,
    )

    val_ld = None
    if val_windows is not None and len(val_windows) > 0:
        val_ds = WindowDataset(val_windows, augment=None)
        val_ld = DataLoader(val_ds, batch_size=tcfg.batch_size, shuffle=False)

    history = {"train_mse": [], "val_mse": []}
    for epoch in range(tcfg.epochs):
        model.train()
        running, n = 0.0, 0
        for x in train_ld:
            x = x.to(device, non_blocking=True)
            y = model(x)
            loss = F.mse_loss(y, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
            n += x.size(0)
        train_mse = running / max(1, n)

        val_mse = float("nan")
        if val_ld is not None:
            model.eval()
            running, n = 0.0, 0
            with torch.no_grad():
                for x in val_ld:
                    x = x.to(device)
                    y = model(x)
                    running += F.mse_loss(y, x, reduction="sum").item()
                    n += x.numel()
            val_mse = running / max(1, n)

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        if verbose:
            print(
                f"epoch {epoch + 1:3d}/{tcfg.epochs}  "
                f"train_mse={train_mse:.5f}  val_mse={val_mse:.5f}"
            )
    return history


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
@torch.no_grad()
def reconstruction_error(
    model: TCNAutoencoder,
    windows: np.ndarray,
    device: str | None = None,
    batch_size: int = 128,
    reduction: str = "sample",  # "sample" -> (N, L), "window" -> (N,)
) -> np.ndarray:
    """Return per-sample or per-window reconstruction error (squared error)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval().to(device)

    outs = []
    for i in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[i : i + batch_size]).float().to(device)
        y = model(batch)
        err = (y - batch).pow(2).mean(dim=-1)  # (B, L)
        outs.append(err.cpu().numpy())
    err = np.concatenate(outs, axis=0)  # (N, L)
    if reduction == "window":
        return err.mean(axis=1)
    return err


# --------------------------------------------------------------------------
if __name__ == "__main__":
    from synthetic_data import FaultSynthesizer
    from preprocessing import per_instance_zscore
    from data_utils import make_windows
    from augmentations import DEFAULT_PIPELINE

    print("Generating synthetic training data …")
    synth = FaultSynthesizer(seed=0)
    healthy = [synth.generate_healthy(2000) for _ in range(80)]
    faulty = [
        synth.generate(2000, inject_fault=True, n_faults=1)[:2] for _ in range(10)
    ]

    train_windows = np.concatenate(
        [make_windows(per_instance_zscore(r, 50), 200, 50) for r in healthy[:60]],
        axis=0,
    )
    val_windows = np.concatenate(
        [make_windows(per_instance_zscore(r, 50), 200, 50) for r in healthy[60:]],
        axis=0,
    )
    print("train windows:", train_windows.shape, "val windows:", val_windows.shape)

    model = TCNAutoencoder()
    print("params:", sum(p.numel() for p in model.parameters()))

    train_tcn_ae(
        model,
        train_windows,
        val_windows,
        augment=DEFAULT_PIPELINE,
        tcfg=TrainConfig(epochs=5),
    )

    # Score a faulty recording
    fsig, flab = faulty[0]
    fwin = make_windows(per_instance_zscore(fsig, 50), 200, 50)
    err = reconstruction_error(model, fwin, reduction="window")
    print(
        "faulty recording window errors — min/mean/max:",
        err.min().round(4),
        err.mean().round(4),
        err.max().round(4),
    )
