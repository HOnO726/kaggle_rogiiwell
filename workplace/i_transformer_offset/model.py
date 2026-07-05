"""model.py — dip 残差予測 Cross-Attention Transformer

horizontal を query、typewell を memory とし、cross-attention で typewell を参照しながら
各点の **window-relative dip 残差**（`dip_resid(t) - dip_resid(anchor)`）を予測する。

最終 TVT は実行側で `baseline_TVT + dip_resid(anchor) + 予測dip_rel` として復元する。

入力次元は dataset.py の HORIZ_DIM / TYPEWELL_DIM に対応。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """標準的な sinusoidal 位置エンコーディング（batch_first 前提）。"""

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, d_model)
        return x + self.pe[:, : x.size(1)]


class WellDipTransformer(nn.Module):
    """typewell を参照して horizontal 各点の dip 残差を回帰する encoder-decoder。

    Args:
        horiz_dim:   horizontal 入力特徴次元
        typewell_dim: typewell 入力特徴次元
        d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout:
            Transformer のハイパーパラメータ
        max_len: 位置エンコーディングの最大長
    """

    def __init__(
        self,
        horiz_dim: int,
        typewell_dim: int,
        d_model: int = 192,
        nhead: int = 8,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 4096,
    ):
        super().__init__()
        self.horiz_proj = nn.Linear(horiz_dim, d_model)
        self.typewell_proj = nn.Linear(typewell_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.typewell_encoder = nn.TransformerEncoder(
            enc_layer, num_encoder_layers, enable_nested_tensor=False
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_decoder_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        horiz_x: torch.Tensor,        # (B, T_h, horiz_dim)
        typewell_x: torch.Tensor,     # (B, T_tw, typewell_dim)
        horiz_pad_mask: torch.Tensor,     # (B, T_h)  True=padding
        typewell_pad_mask: torch.Tensor,  # (B, T_tw) True=padding
    ) -> torch.Tensor:                # (B, T_h) 各点の dip_rel 予測（正規化スケール）
        # 1) typewell を符号化 → memory
        mem = self.typewell_proj(typewell_x)
        mem = self.pos_encoder(mem)
        mem = self.typewell_encoder(mem, src_key_padding_mask=typewell_pad_mask)

        # 2) horizontal を query として cross-attention
        h = self.horiz_proj(horiz_x)
        h = self.pos_encoder(h)
        out = self.decoder(
            tgt=h,
            memory=mem,
            tgt_key_padding_mask=horiz_pad_mask,
            memory_key_padding_mask=typewell_pad_mask,
        )
        return self.head(out).squeeze(-1)
