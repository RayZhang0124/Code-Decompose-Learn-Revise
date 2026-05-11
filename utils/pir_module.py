# utils/pir/pir_module.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PIRConfig:
    k: int = 8
    metric: str = "cosine"   # "cosine" or "l2"
    # revision strength
    tau: float = 1.0         # threshold on uncertainty scalar (after normalization)
    gamma: float = 1.0       # scaling for (u - tau)+
    # how to reduce step-wise u_hat -> scalar
    reduce: str = "mean"     # "mean" or "max"


class PIRModule(nn.Module):
    """
    Global revision only:
      y_rev = y_hat + lambda(u) * Delta_residual_from_neighbors

    memory stores:
      mem_x:   [N, L, 1]
      mem_res: [N, H, 1]   (historical residual sequences, e.g., y_true - y_hat_backbone on train)
    """

    def __init__(self, ue: nn.Module, cfg: PIRConfig):
        super().__init__()
        self.ue = ue
        self.cfg = cfg

        self.register_buffer("mem_x", torch.empty(0))
        self.register_buffer("mem_res", torch.empty(0))

    @torch.no_grad()
    def build_memory(self, mem_x: torch.Tensor, mem_res: torch.Tensor):
        """
        mem_x: [N,L,1], mem_res: [N,H,1]
        """
        assert mem_x.ndim == 3 and mem_x.size(-1) == 1
        assert mem_res.ndim == 3 and mem_res.size(-1) == 1
        assert mem_x.size(0) == mem_res.size(0)
        self.mem_x = mem_x.contiguous()
        self.mem_res = mem_res.contiguous()

    def _compute_sim(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B,L,1]
        return sim: [B,N]
        """
        B, L, _ = x.shape
        N = self.mem_x.size(0)
        assert N > 0, "Memory is empty. Call build_memory() first."

        x_flat = x.view(B, L)                  # [B,L]
        mem_flat = self.mem_x.view(N, L)       # [N,L]

        if self.cfg.metric == "cosine":
            x_n = F.normalize(x_flat, dim=-1)
            m_n = F.normalize(mem_flat, dim=-1)
            sim = x_n @ m_n.t()                # [B,N]
            return sim
        elif self.cfg.metric == "l2":
            # convert to similarity: -||x-m||2
            # [B,1,L] - [1,N,L] -> [B,N,L]
            diff = x_flat.unsqueeze(1) - mem_flat.unsqueeze(0)
            dist2 = (diff * diff).sum(dim=-1)  # [B,N]
            return -dist2
        else:
            raise ValueError(f"Unknown metric: {self.cfg.metric}")

    def _reduce_u(self, u_hat: torch.Tensor) -> torch.Tensor:
        """
        u_hat: [B,H,1] -> scalar [B,1,1]
        """
        if self.cfg.reduce == "mean":
            s = u_hat.mean(dim=1, keepdim=True)
        elif self.cfg.reduce == "max":
            s = u_hat.max(dim=1, keepdim=True).values
        else:
            raise ValueError(f"Unknown reduce: {self.cfg.reduce}")
        return s  # [B,1,1]

    def forward(self, x: torch.Tensor, y_hat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B,L,1], y_hat: [B,H,1]
        return:
          y_rev: [B,H,1]
          u_hat: [B,H,1]
        """
        u_hat = self.ue(x, y_hat)  # [B,H,1]

        # strength
        u_s = self._reduce_u(u_hat)  # [B,1,1]
        lam = torch.relu(u_s - self.cfg.tau) * self.cfg.gamma  # [B,1,1]

        # retrieve neighbors
        sim = self._compute_sim(x)                 # [B,N]
        topv, topi = torch.topk(sim, k=min(self.cfg.k, sim.size(1)), dim=1)  # [B,K]

        # weights
        w = F.softmax(topv, dim=1)  # [B,K]

        # residual aggregation: mem_res[topi]
        # mem_res: [N,H,1] -> gather -> [B,K,H,1]
        mem_res = self.mem_res
        B, K = topi.shape
        H = mem_res.size(1)

        gathered = mem_res[topi.reshape(-1)].view(B, K, H, 1)  # [B,K,H,1]
        delta = (gathered * w.view(B, K, 1, 1)).sum(dim=1)     # [B,H,1]

        y_rev = y_hat + lam * delta
        return y_rev, u_hat
