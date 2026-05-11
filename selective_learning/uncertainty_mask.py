# selective_learning/uncertainty_mask.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class UncertaintyMaskConfig:
    pred_len: int
    r_u: float = 0.2           # mask ratio, drop top r_u most-uncertain abs steps
    warmup_epochs: int = 1     # epoch <= warmup: no mask
    device: str = "cpu"        # store history on cpu to save GPU memory


class UncertaintyMaskController:
    """
    Epoch-wise uncertainty masking (uncertainty-only).
    Mirrors the diagonal aggregation idea in Selective Learning code:
      absolute_time_id = sample_idx + horizon_step
    We compute per-absolute-time variance of residual and mask the high-variance tail.

    Key design:
      - during epoch: store residual for each sample_idx: [pred_len]
      - epoch end: build abs_time variance: [num_samples + pred_len - 1]
      - next epoch: for each batch, map abs_time mask back to [B, pred_len]
    """

    def __init__(self, num_samples: int, cfg: UncertaintyMaskConfig):
        assert 0.0 < cfg.r_u < 1.0
        self.num_samples = int(num_samples)
        self.cfg = cfg

        # history residual per sample: [N, H]
        self.history_residual: Optional[torch.Tensor] = None
        # abs-time mask: [N + H - 1] bool, True means KEEP
        self.abs_keep_mask: Optional[torch.Tensor] = None

        self.epoch = 0

    def start_epoch(self, epoch: int):
        self.epoch = int(epoch)
        if self.history_residual is None:
            self.history_residual = torch.empty(
                (self.num_samples, self.cfg.pred_len),
                device=self.cfg.device,
                dtype=torch.float32,
            )
        # optional: you can reset/overwrite each epoch
        # we overwrite on-the-fly as batches come in

    @torch.no_grad()
    def update_history(self, sample_idx: torch.Tensor, residual: torch.Tensor):
        """
        sample_idx: [B] long
        residual:   [B, H] float, absolute error
        """
        if self.history_residual is None:
            raise RuntimeError("Call start_epoch() before update_history().")

        # move to history device
        idx = sample_idx.to(self.history_residual.device)
        res = residual.detach().to(self.history_residual.device)

        self.history_residual[idx] = res

    @torch.no_grad()
    def end_epoch(self):
        """
        Compute abs-time variance and update abs_keep_mask for next epoch.
        abs_time_id = sample_idx + t
        """
        H = self.cfg.pred_len
        N = self.num_samples
        res = self.history_residual  # [N,H]
        if res is None:
            raise RuntimeError("No residual history collected.")

        # ids: [N,H]
        ids = (torch.arange(N, device=res.device)[:, None] +
               torch.arange(H, device=res.device)[None, :])

        # Flatten for scatter
        ids_flat = ids.reshape(-1)                 # [N*H]
        x_flat = res.reshape(-1)                   # [N*H]

        # Compute per-id mean and mean of squares
        out_len = N + H - 1
        sum_x = torch.zeros(out_len, device=res.device)
        sum_x2 = torch.zeros(out_len, device=res.device)

        sum_x.scatter_add_(0, ids_flat, x_flat)
        sum_x2.scatter_add_(0, ids_flat, x_flat * x_flat)

        counts = torch.bincount(ids_flat, minlength=out_len).to(res.dtype).clamp_min(1.0)

        mean = sum_x / counts
        var = (sum_x2 / counts) - mean * mean      # [out_len]

        # threshold: keep low-variance, drop top r_u
        # i.e., drop var >= quantile(1-r_u)
        thr = torch.quantile(var, 1.0 - self.cfg.r_u)
        keep = var < thr

        self.abs_keep_mask = keep  # bool on history device

    @torch.no_grad()
    def get_batch_keep_mask(self, sample_idx: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Returns keep mask for this batch: [B,H] float (0/1),
        applying warmup_epochs (mask all ones during warmup).
        """
        B = sample_idx.shape[0]
        H = self.cfg.pred_len

        if (self.epoch < self.cfg.warmup_epochs) or (self.abs_keep_mask is None):
            return torch.ones((B, H), device=device, dtype=torch.float32)

        # map to abs time ids
        idx = sample_idx.to(self.abs_keep_mask.device)  # history device
        abs_ids = idx[:, None] + torch.arange(H, device=self.abs_keep_mask.device)[None, :]  # [B,H]
        keep = self.abs_keep_mask[abs_ids]  # bool [B,H]

        return keep.to(device=device, dtype=torch.float32)
