# models/ProposedModel.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


@dataclass
class ProposedConfig:
    # task
    seq_len: int
    pred_len: int

    # iTransformer params
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 2
    d_ff: int = 2048
    dropout: float = 0.1
    activation: str = "gelu"
    factor: int = 1
    embed: str = "timeF"
    freq: str = "h"   # or "30min"
    use_norm: bool = True


class ProposedModel(nn.Module):
    """
    Proposed model:
      - BRDL=False: vanilla iTransformer on univariate input
      - BRDL=True:  iTransformer on [x, zeros(decomp_tokens)] and an extra decomp head supervised by decomp_gt + mask
    """

    def __init__(
        self,
        cfg: ProposedConfig,
        n_components: int,
        flag_BRDL: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.flag_BRDL = flag_BRDL

        # number of decomposition components (tokens)
        # (trend/detail count) = n_components
        self.n_components = int(n_components)

        # token count (variate count) for iTransformer
        # - if BRDL: tokens = 1 (raw) + n_components (decomp tokens)
        # - else: tokens = 1
        self.n_tokens = 1 + self.n_components if self.flag_BRDL else 1

        # embedding: DataEmbedding_inverted expects input [B, L, N]
        self.enc_embedding = DataEmbedding_inverted(
            cfg.seq_len, cfg.d_model, cfg.embed, cfg.freq, cfg.dropout
        )

        # encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            cfg.factor,
                            attention_dropout=cfg.dropout,
                            output_attention=False,
                        ),
                        cfg.d_model,
                        cfg.n_heads,
                    ),
                    cfg.d_model,
                    cfg.d_ff,
                    dropout=cfg.dropout,
                    activation=cfg.activation,
                )
                for _ in range(cfg.e_layers)
            ],
            norm_layer=nn.LayerNorm(cfg.d_model),
        )

        # forecast head: token-wise -> pred_len
        self.forecast_head = nn.Linear(cfg.d_model, cfg.pred_len, bias=True)

        # decomp head (only if BRDL)
        # output: per time-step per component => [B, L, n_components]
        if self.flag_BRDL:
            self.decomp_head = nn.Linear(cfg.d_model, cfg.seq_len, bias=True)

    def _build_input_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, 1]
        return x_in: [B, L, N_tokens]
        """
        if not self.flag_BRDL:
            return x  # [B,L,1]

        B, L, _ = x.shape
        zeros = torch.zeros((B, L, self.n_components), device=x.device, dtype=x.dtype)
        x_in = torch.cat([x, zeros], dim=-1)  # [B,L,1+n_components]
        return x_in

    def forward(
        self,
        x: torch.Tensor,                  # [B,L,1]
        x_mark: Optional[torch.Tensor],    # [B,L,d_mark] or None
        y_all: Optional[torch.Tensor] = None,       # [B,label+pred,1]
        y_mark: Optional[torch.Tensor] = None,      # [B,label+pred,d_mark]
        decomp_gt: Optional[torch.Tensor] = None,   # [B,L,n_components]
        decomp_mask: Optional[torch.Tensor] = None, # [B,L]
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Returns dict:
          pred: [B, pred_len, 1]
          decomp_pred: [B, L, n_components] or None
        """
        # normalization (Non-stationary Transformer style)
        if self.cfg.use_norm:
            means = x.mean(1, keepdim=True).detach()
            x_norm = x - means
            stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_norm = x_norm / stdev
        else:
            x_norm = x
            means, stdev = None, None

        x_in = self._build_input_tokens(x_norm)  # [B,L,N_tokens]
        # embedding: [B,L,N] -> [B,N,E]
        enc_out = self.enc_embedding(x_in, x_mark)
        # encoder: [B,N,E] -> [B,N,E]
        enc_out, _ = self.encoder(enc_out, attn_mask=None)

        # forecast: we use token 0 (raw token) to predict future
        raw_token = enc_out[:, 0:1, :]  # [B,1,E]
        pred = self.forecast_head(raw_token).permute(0, 2, 1)  # [B,pred_len,1]

        # de-normalize
        if self.cfg.use_norm:
            pred = pred * stdev[:, 0, :].unsqueeze(1).repeat(1, self.cfg.pred_len, 1)
            pred = pred + means[:, 0, :].unsqueeze(1).repeat(1, self.cfg.pred_len, 1)

        decomp_pred = None
        if self.flag_BRDL:
            # use component tokens (1..n_components), each token predicts a length-L sequence
            k = self.n_components
            comp_tokens = enc_out[:, 1:1 + k, :]  # ✅ 只取分解 token
            # [B,k,E] -> [B,k,L] -> [B,L,k]
            decomp_pred = self.decomp_head(comp_tokens).permute(0, 2, 1).contiguous()

        if return_dict:
            return {
                "pred": pred,
                "decomp_pred": decomp_pred,
            }

        return pred
