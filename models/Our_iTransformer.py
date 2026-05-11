import torch
import torch.nn as nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted


class ITransformerForecastOnly(nn.Module):
    """
    Forecast-only iTransformer backbone.
    - Input:  x_enc [B, L, N], x_mark_enc [B, L, d_mark] (optional)
    - Output: out_all [B, label_len + pred_len, N]
      (the last pred_len is the forecast; the first label_len is padding)
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.use_norm = getattr(configs, "use_norm", 1)

        # Embedding (inverted: [B,L,N] -> [B,N,E])
        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )

        # Encoder-only
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False, configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False
                        ),
                        configs.d_model,
                        configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )

        # Project each token embedding to pred_len
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc=None):
        """
        Returns y_hat: [B, pred_len, N]
        """
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()  # [B,1,N]
            x = x_enc - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev
        else:
            x = x_enc
            means = None
            stdev = None

        _, _, N = x.shape  # [B,L,N]

        # [B,L,N] -> [B,N,E]
        enc_out = self.enc_embedding(x, x_mark_enc)
        enc_out, _ = self.encoder(enc_out, attn_mask=None)  # [B,N,E]

        # [B,N,E] -> [B,N,H] -> [B,H,N]
        y_hat = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]

        if self.use_norm:
            y_hat = y_hat * stdev[:, 0, :].unsqueeze(1) + means[:, 0, :].unsqueeze(1)

        return y_hat  # [B,H,N]

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        Keep signature consistent with Dataset_Custom runners.
        x_dec/x_mark_dec are not used (encoder-only), but accepted for compatibility.

        Returns:
            out_all: [B, label_len + pred_len, N]
        """
        y_hat = self.forecast(x_enc, x_mark_enc)  # [B,H,N]

        # pad to align with seq_y length: [B, label_len + H, N]
        B, H, N = y_hat.shape
        pad = torch.zeros(B, self.label_len, N, device=y_hat.device, dtype=y_hat.dtype)
        self.cat = torch.cat([pad, y_hat], dim=1)
        out_all = self.cat

        return out_all

    @torch.no_grad()
    def predict(self, x_enc, x_mark_enc=None):
        """
        Convenience API for your custom inference scripts.
        Returns [B,pred_len,N]
        """
        self.eval()
        return self.forecast(x_enc, x_mark_enc)
