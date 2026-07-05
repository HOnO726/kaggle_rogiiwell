"""model.py — offset well を memory として参照する Cross-Attention Transformer

i_transformer_offset の WellDipTransformer を IDEA.md 案 A で拡張:
  - memory A: typewell（従来どおり self-attn encoder + positional encoding）
  - memory B: offset wells の生系列トークン（MLP projection のみ。
    Δu を明示チャネルで持つため positional encoding は掛けない — 系列順序でなく
    空間位置で照合させる）
  - 両者を連結して 1 本の memory とし、source-type embedding（typewell/offset）を
    加算して区別。既存 nn.TransformerDecoder を無改造で利用できる。

offset が空（T_off=0 または全パディング）でも、連結 memory には必ず typewell
トークンが残るため fully-masked attention の NaN は発生しない
（= offset 無し坑井は自然に typewell-only へフォールバック）。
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


class WellOffsetTransformer(nn.Module):
    """typewell + offset wells を memory に持つ dip 残差回帰 encoder-decoder。

    Args:
        horiz_dim:    horizontal 入力特徴次元
        typewell_dim: typewell 入力特徴次元
        offset_dim:   offset memory トークン特徴次元（dataset.OFF_MEM_DIM）
        d_model, nhead, num_encoder_layers, num_decoder_layers, dim_feedforward, dropout:
            Transformer のハイパーパラメータ
        max_len: 位置エンコーディングの最大長（horizontal / typewell に適用）
    """

    def __init__(
        self,
        horiz_dim: int,
        typewell_dim: int,
        offset_dim: int,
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
        # offset トークンは点ごとの MLP で埋め込む（PE 無し・自己注意なし）
        self.offset_proj = nn.Sequential(
            nn.Linear(offset_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # source-type embedding: 0=typewell, 1=offset
        self.src_type_emb = nn.Embedding(2, d_model)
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
        offset_x: torch.Tensor,       # (B, T_off, offset_dim)  T_off=0 可
        horiz_pad_mask: torch.Tensor,     # (B, T_h)   True=padding
        typewell_pad_mask: torch.Tensor,  # (B, T_tw)  True=padding
        offset_pad_mask: torch.Tensor,    # (B, T_off) True=padding
    ) -> torch.Tensor:                # (B, T_h) 各点の dip_rel 予測（正規化スケール）
        # 1) memory A: typewell を符号化
        mem_tw = self.typewell_proj(typewell_x)
        mem_tw = self.pos_encoder(mem_tw)
        mem_tw = self.typewell_encoder(mem_tw, src_key_padding_mask=typewell_pad_mask)
        mem_tw = mem_tw + self.src_type_emb.weight[0]

        # 2) memory B: offset トークンを射影（PE 無し）。パディング位置は 0 に潰す
        #    （masked key として使われないが、NaN/ゴミの混入を確実に防ぐ）。
        mem_off = self.offset_proj(offset_x) + self.src_type_emb.weight[1]
        mem_off = mem_off.masked_fill(offset_pad_mask.unsqueeze(-1), 0.0)

        # 3) 連結して 1 本の memory に（typewell が必ず居るので全マスクにはならない）
        mem = torch.cat([mem_tw, mem_off], dim=1)
        mem_pad = torch.cat([typewell_pad_mask, offset_pad_mask], dim=1)

        # 4) horizontal を query として cross-attention
        h = self.horiz_proj(horiz_x)
        h = self.pos_encoder(h)
        out = self.decoder(
            tgt=h,
            memory=mem,
            tgt_key_padding_mask=horiz_pad_mask,
            memory_key_padding_mask=mem_pad,
        )
        return self.head(out).squeeze(-1)
