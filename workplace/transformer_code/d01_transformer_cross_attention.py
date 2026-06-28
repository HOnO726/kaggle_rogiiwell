import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=20000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)].to(x.device)


class WellCrossAttentionTransformer(nn.Module):
    def __init__(
        self,
        horiz_input_dim,
        typewell_input_dim=2,
        d_model=128,
        nhead=8,
        num_encoder_layers=2,
        num_decoder_layers=4,
        dim_feedforward=256,
    ):
        super().__init__()

        self.horiz_proj = nn.Linear(horiz_input_dim, d_model)
        self.typewell_proj = nn.Linear(typewell_input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        # typewell の self-attention エンコーダ（地質参照ログを符号化）
        typewell_enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.typewell_encoder = nn.TransformerEncoder(
            typewell_enc_layer, num_layers=num_encoder_layers
        )

        # horizontal の self-attention + typewell への cross-attention
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

        self.output = nn.Linear(d_model, 1)

    def forward(self, horiz_x, typewell_x, typewell_key_padding_mask=None):
        """
        horiz_x: (B, T_h, horiz_input_dim)
        typewell_x: (B, T_tw, typewell_input_dim)
        typewell_key_padding_mask: (B, T_tw) — padding位置はTrue
        戻り値: (B, T_h) — 各時刻のTVT予測値
        """
        print("strat forward")
        # typewell を符号化して memory に
        tw = self.typewell_proj(typewell_x)
        tw = self.pos_encoder(tw)
        print("typewell_proj shape:", tw.shape)
        memory = self.typewell_encoder(
            tw, src_key_padding_mask=typewell_key_padding_mask
        )

        # horizontal を query として typewell memory に cross-attention
        h = self.horiz_proj(horiz_x)
        print("horiz_proj shape:", h.shape)
        h = self.pos_encoder(h)
        print("pos_encoder shape:", h.shape)
        out = self.decoder(
            h, memory, memory_key_padding_mask=typewell_key_padding_mask
        )
        print("decoder output shape:", out.shape)

        return self.output(out).squeeze(-1)  # (B, T_h)
