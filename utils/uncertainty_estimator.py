# utils/pir/uncertainty_estimator.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UEConfig:
    # x encoder
    x_hidden: int = 64
    x_layers: int = 3
    x_kernel: int = 5

    # y_hat encoder
    y_hidden: int = 64
    y_layers: int = 2
    y_kernel: int = 3

    # fusion head
    head_hidden: int = 128
    dropout: float = 0.1


def _conv_stack(in_ch: int, hid: int, layers: int, k: int, dropout: float) -> nn.Sequential:
    assert layers >= 1
    pad = k // 2
    blocks = []
    ch = in_ch
    for i in range(layers):
        blocks += [
            nn.Conv1d(ch, hid, kernel_size=k, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        ch = hid
    return nn.Sequential(*blocks)


class UncertaintyEstimator1DCNN(nn.Module):
    """
    UE(x, y_hat) -> u_hat
    x:     [B, L, 1]
    y_hat: [B, H, 1]
    u_hat: [B, H, 1]   (step-wise uncertainty)
    """

    def __init__(self, cfg: UEConfig):
        super().__init__()
        self.cfg = cfg

        self.x_enc = _conv_stack(
            in_ch=1, hid=cfg.x_hidden, layers=cfg.x_layers, k=cfg.x_kernel, dropout=cfg.dropout
        )
        self.y_enc = _conv_stack(
            in_ch=1, hid=cfg.y_hidden, layers=cfg.y_layers, k=cfg.y_kernel, dropout=cfg.dropout
        )

        fuse_in = cfg.y_hidden + cfg.x_hidden
        self.head = nn.Sequential(
            nn.Linear(fuse_in, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def forward(self, x: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        """
        x: [B,L,1], y_hat: [B,H,1]
        return: [B,H,1]
        """
        assert x.ndim == 3 and x.size(-1) == 1, f"x must be [B,L,1], got {tuple(x.shape)}"
        assert y_hat.ndim == 3 and y_hat.size(-1) == 1, f"y_hat must be [B,H,1], got {tuple(y_hat.shape)}"

        # --- encode x ---
        # conv expects [B,C,T]
        x_t = x.transpose(1, 2)  # [B,1,L]
        x_feat = self.x_enc(x_t)  # [B,Cx,L]
        x_ctx = x_feat.mean(dim=-1)  # global average pool -> [B,Cx]

        # --- encode y_hat ---
        y_t = y_hat.transpose(1, 2)  # [B,1,H]
        y_feat = self.y_enc(y_t)     # [B,Cy,H]
        y_feat = y_feat.transpose(1, 2)  # [B,H,Cy]

        # --- fuse ---
        B, H, Cy = y_feat.shape
        x_ctx_rep = x_ctx.unsqueeze(1).expand(B, H, x_ctx.size(-1))  # [B,H,Cx]
        fused = torch.cat([y_feat, x_ctx_rep], dim=-1)               # [B,H,Cy+Cx]

        u = self.head(fused)  # [B,H,1]
        # 这里不做 clip；你要求“正常归一化即可，不需要clip”
        return u


def normalize_residual(res: torch.Tensor, mode: str = "per_sample_mean", eps: float = 1e-6) -> torch.Tensor:
    """
    res: [B,H,1] absolute residual
    return: normalized residual (same shape)

    mode:
      - "per_sample_mean": divide by (mean over H for each sample)
      - "global_mean": divide by (mean over batch and H)
      - "none": no normalization
    """
    if mode == "none":
        return res
    if mode == "per_sample_mean":
        denom = res.mean(dim=1, keepdim=True).clamp_min(eps)  # [B,1,1]
        return res / denom
    if mode == "global_mean":
        denom = res.mean().clamp_min(eps)
        return res / denom
    raise ValueError(f"Unknown normalize mode: {mode}")
