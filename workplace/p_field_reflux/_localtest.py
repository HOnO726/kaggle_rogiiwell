# === CONFIG: パス設定 ===
import os
from pathlib import Path

LOCAL = os.environ.get("SUBMIT_LOCAL", "0") == "1"
if LOCAL:
    # ローカル検証(repo データ・学習済みモデル)
    REPO = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path(".")
    DATA_ROOT = REPO / "data_rogii"
    WORK = REPO / "workplace"
    MODEL_FILES = [
        ("p",   WORK / "p_field_reflux" / "best_model.pt"),
        ("k",   WORK / "k_offset_attention" / "best_model.pt"),
        ("ln",  WORK / "l_transformer_onewindow" / "best_model_noaug.pt"),
        ("i",   WORK / "i_transformer_offset" / "best_model.pt"),
        ("i43", WORK / "i_transformer_offset" / "best_model_s43.pt"),
    ]
    OUT_PATH = WORK / "p_field_reflux" / "submission_localtest.csv"
else:
    # Kaggle: 競技データ dir と、モデルweightsをアップしたDataset dir を指定
    DATA_ROOT = Path("/kaggle/input/CHANGE-ME-competition")   # TODO: train/ test/ sample_submission.csv を含む
    MODEL_DIR = Path("/kaggle/input/CHANGE-ME-model")         # TODO: 下の 5 ファイルを含む
    MODEL_FILES = [
        ("p",   MODEL_DIR / "p_best_model.pt"),
        ("k",   MODEL_DIR / "k_best_model.pt"),
        ("ln",  MODEL_DIR / "ln_best_model.pt"),
        ("i",   MODEL_DIR / "i_best_model.pt"),
        ("i43", MODEL_DIR / "i_best_model_s43.pt"),
    ]
    OUT_PATH = Path("/kaggle/working/submission.csv")

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR  = DATA_ROOT / "test"
SAMPLE_SUB = DATA_ROOT / "sample_submission.csv"
print("DATA_ROOT:", DATA_ROOT, "| exists:", DATA_ROOT.exists())
for role, p in MODEL_FILES:
    print(f"model[{role}]:", p, "| exists:", p.exists())


import json, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from types import SimpleNamespace


# ============ 特徴量生成 (学習時 e00_make_features.py と同一) ============
GEOLOGY_SEED = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
SMOOTH_WINDOW = 11
N_NEAREST = 2
EPS = 1e-6

def find_ps_index(tvt_input):
    isna = tvt_input.isna().to_numpy()
    if not isna.any():
        return len(tvt_input)
    return int(np.argmax(isna))

def impute_gr(gr):
    missing = gr.isna().to_numpy().astype(np.int8)
    imp = gr.interpolate(method="linear", limit_direction="both")
    if imp.isna().all():
        imp = imp.fillna(0.0)
    else:
        imp = imp.ffill().bfill()
    return imp.to_numpy(dtype=float), missing

def rolling_mean(x, window):
    if len(x) == 0:
        return x
    return pd.Series(x).rolling(window, center=True, min_periods=1).mean().to_numpy()

def azimuth_sincos(dx, dy):
    az = np.arctan2(dy, dx)
    return np.sin(az), np.cos(az)

def nearest_typewell_tvt(h_gr, tw_gr, tw_tvt, k=N_NEAREST):
    H = len(h_gr); T = len(tw_gr); k = min(k, T)
    diff = np.abs(h_gr[:, None] - tw_gr[None, :])
    part = np.argpartition(diff, kth=min(k, T - 1), axis=1)[:, :k]
    rows = np.arange(H)[:, None]
    order = np.argsort(diff[rows, part], axis=1)
    idx = part[rows, order]
    return tw_tvt[idx], tw_gr[idx]

def process_well(well_id, horiz_path, tw_path, geology_vocab, do_match=True):
    h = pd.read_csv(horiz_path); tw = pd.read_csv(tw_path)
    n_h, n_tw = len(h), len(tw)
    has_tvt = "TVT" in h.columns
    gr_pool = np.concatenate([h["GR"].to_numpy(dtype=float), tw["GR"].to_numpy(dtype=float)])
    gr_pool = gr_pool[~np.isnan(gr_pool)]
    gr_mu = float(gr_pool.mean()) if gr_pool.size else 0.0
    gr_sd = float(gr_pool.std()) if gr_pool.size else 1.0
    if gr_sd < EPS: gr_sd = 1.0
    MD = h["MD"].to_numpy(float); X = h["X"].to_numpy(float)
    Y = h["Y"].to_numpy(float); Z = h["Z"].to_numpy(float)
    tvt_input = h["TVT_input"]
    gr_imp, gr_missing = impute_gr(h["GR"])
    ps = find_ps_index(tvt_input); anchor = max(ps - 1, 0)
    z_anchor = Z[anchor]; md_anchor = MD[anchor]; x_anchor = X[anchor]; y_anchor = Y[anchor]
    tvt_input_np = tvt_input.to_numpy(float); tvt_anchor = tvt_input_np[anchor]
    if np.isnan(tvt_anchor) and has_tvt:
        tvt_anchor = float(h["TVT"].to_numpy(float)[anchor])
    if np.isnan(tvt_anchor): tvt_anchor = 0.0
    dMD = np.diff(MD, prepend=MD[0]); dX = np.diff(X, prepend=X[0])
    dY = np.diff(Y, prepend=Y[0]); dZ = np.diff(Z, prepend=Z[0])
    dxy = np.sqrt(dX**2 + dY**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        inc = np.where(np.abs(dMD) > EPS, dZ / dMD, 0.0)
    az_sin, az_cos = azimuth_sincos(dX, dY)
    cum_dxy = np.cumsum(dxy) - np.cumsum(dxy)[anchor]
    gr_norm = (gr_imp - gr_mu) / gr_sd
    gr_smooth = rolling_mean(gr_imp, SMOOTH_WINDOW)
    baseline_tvt = tvt_anchor - (Z - z_anchor)
    known_dip_resid = tvt_input_np - baseline_tvt
    out_h = {"X": X, "Y": Y, "Z": Z, "cum_dxy": cum_dxy,
             "az_sin": az_sin, "az_cos": az_cos,
             "gr_missing": gr_missing, "gr_norm": gr_norm,
             "ps_idx": ps, "baseline_TVT": baseline_tvt,
             "known_dip_resid": known_dip_resid}
    if do_match:
        tw_gr_imp_full, _ = impute_gr(tw["GR"]); tw_tvt_full = tw["TVT"].to_numpy(float)
        nn_tvt, _ = nearest_typewell_tvt(gr_imp, tw_gr_imp_full, tw_tvt_full)
        out_h["tw_tvt_nn1"] = nn_tvt[:, 0]; out_h["tw_tvt_nn2"] = nn_tvt[:, 1]
    if has_tvt:
        TVT = h["TVT"].to_numpy(float)
        out_h["dip_resid"] = TVT - baseline_tvt
    else:
        out_h["dip_resid"] = np.full(n_h, np.nan)
    df_h = pd.DataFrame(out_h)
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr_imp, _ = impute_gr(tw["GR"])
    tw_dtvt = np.diff(tw_tvt, prepend=tw_tvt[0]); tw_dgr = np.diff(tw_gr_imp, prepend=tw_gr_imp[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        dgr_dtvt = np.where(np.abs(tw_dtvt) > EPS, tw_dgr / tw_dtvt, 0.0)
    df_tw = pd.DataFrame({"TVT": tw_tvt, "gr_norm": (tw_gr_imp - gr_mu) / gr_sd,
                          "dGR_dTVT": dgr_dtvt, "GR_smooth": rolling_mean(tw_gr_imp, SMOOTH_WINDOW)})
    return df_h, df_tw


# ============ モデル (model.py [=k_] + i_ の WellDipTransformer) ============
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

# ============ 正規化定数 / ネットワーク入力次元 ============
HORIZ_DIM = 18; TYPEWELL_DIM = 4
GR_REL_TAU = 8.0
POS_SCALE = 1000.0; Z_SCALE = 100.0; TVT_SCALE = 1000.0; DIP_SCALE = 100.0
CAND_CLIP = 500.0; DGRDTVT_CLIP = 8.0
OFF_DMAX = 1500.0; OFF_AZMAX = 30.0; OFF_K = 3; OFF_CONF_D0 = 500.0
OFF_MEM_DIM = 7; OFF_TOK_PER_WELL = 512; OFF_U_MARGIN = 500.0
FIELD_SIG0 = 10.0    # p_ の ch17 信頼度 exp(-σ_OK/SIG0)（σ_OK は較正済み）

def _rolling_mean(x, window=11):
    if len(x) == 0: return x
    return pd.Series(x).rolling(window, center=True, min_periods=1).mean().to_numpy()

def _gr_reliability(missing, tau=GR_REL_TAU):
    n = len(missing)
    if n == 0: return np.zeros(0, dtype=np.float32)
    obs = np.where(missing < 0.5)[0]
    if len(obs) == 0: return np.zeros(n, dtype=np.float32)
    pos = np.arange(n); j = np.searchsorted(obs, pos)
    left = np.where(j > 0, pos - obs[np.clip(j - 1, 0, len(obs) - 1)], n)
    right = np.where(j < len(obs), obs[np.clip(j, 0, len(obs) - 1)] - pos, n)
    dist = np.minimum(left, right).astype(np.float32)
    return np.exp(-dist / tau).astype(np.float32)

class WellArraysDF:
    """process_well の DataFrame からモデル入力用配列を構築(学習時 WellArrays と同一)。"""
    def __init__(self, df_h, df_tw, is_test):
        self.n = len(df_h); self.ps = int(df_h["ps_idx"].iloc[0])
        f = lambda s: df_h[s].to_numpy(np.float32)
        self.X = f("X"); self.Y = f("Y"); self.Z = f("Z"); self.cum = f("cum_dxy")
        self.gr_norm = f("gr_norm"); self.gr_missing = f("gr_missing")
        self.gr_rel = _gr_reliability(self.gr_missing)
        self.az_sin = f("az_sin"); self.az_cos = f("az_cos")
        self.baseline = f("baseline_TVT")
        self.nn1 = f("tw_tvt_nn1"); self.nn2 = f("tw_tvt_nn2")
        self.dip = df_h["known_dip_resid" if is_test else "dip_resid"].to_numpy(np.float32)
        self.dZ = np.diff(self.Z, prepend=self.Z[0]).astype(np.float32)
        self.dgr_norm = np.diff(self.gr_norm, prepend=self.gr_norm[0]).astype(np.float32)
        self.gr_smooth = _rolling_mean(self.gr_norm).astype(np.float32)
        self.tw_n = len(df_tw)
        self.tw_gr = df_tw["gr_norm"].to_numpy(np.float32)
        self.tw_dgrdtvt = df_tw["dGR_dTVT"].to_numpy(np.float32)
        self.tw_tvt = df_tw["TVT"].to_numpy(np.float32)
        self.tw_gr_smooth = _rolling_mean(self.tw_gr).astype(np.float32)
        self.off_dip = np.zeros(self.n, dtype=np.float32)
        self.off_dist = np.float32(OFF_DMAX); self.off_cov = np.float32(0.0)
        self.u = None; self.off_srcs = []          # offset memory 用（p_/k_/ln）
        self.field_dip = np.full(self.n, np.nan, dtype=np.float32)   # OK field ext（p_ の ch16）
        self.field_sig = np.full(self.n, np.nan, dtype=np.float32)   # 事後 σ[ft]（p_ の ch17）

class PoolWell:
    __slots__ = ("X", "Y", "Z", "gr", "dip")
    def __init__(self, X, Y, Z, gr, dip):
        self.X = X; self.Y = Y; self.Z = Z; self.gr = gr; self.dip = dip

def build_window(w, s, e, a, stats, tw_max, field_mode=False):
    """field_mode=False: ch16/17 = 手作り転写 dip + 定数信頼度（k_/ln/i/i43 の学習時仕様）
    field_mode=True : ch16/17 = OK field(アンカー相対) + exp(-σ_OK/SIG0)（p_ の学習時仕様）"""
    sl = slice(s, e); Lw = e - s; idx = np.arange(s, e)
    Xa, Ya, Za, cda = w.X[a], w.Y[a], w.Z[a], w.cum[a]
    base = w.baseline[sl]; dip_win = w.dip[sl]; a_loc = a - s
    dip_a = float(dip_win[a_loc]) if not np.isnan(dip_win[a_loc]) else 0.0
    feat = np.zeros((Lw, HORIZ_DIM), dtype=np.float32)
    feat[:, 0] = (w.X[sl] - Xa) / POS_SCALE
    feat[:, 1] = (w.Y[sl] - Ya) / POS_SCALE
    feat[:, 2] = (w.Z[sl] - Za) / Z_SCALE
    feat[:, 3] = (w.cum[sl] - cda) / POS_SCALE
    feat[:, 4] = w.az_sin[sl]; feat[:, 5] = w.az_cos[sl]
    feat[:, 6] = w.dZ[sl] / stats["dz_std"]
    feat[:, 7] = w.gr_norm[sl]; feat[:, 8] = w.gr_missing[sl]
    feat[:, 9] = w.dgr_norm[sl] / stats["dgr_std"]; feat[:, 10] = w.gr_smooth[sl]
    gr_rel = w.gr_rel[sl]
    cand1 = np.clip(w.nn1[sl] - base, -CAND_CLIP, CAND_CLIP)
    cand2 = np.clip(w.nn2[sl] - base, -CAND_CLIP, CAND_CLIP)
    feat[:, 11] = ((cand1 - dip_a) / DIP_SCALE) * gr_rel
    feat[:, 12] = ((cand2 - dip_a) / DIP_SCALE) * gr_rel
    known = idx <= a
    dip_ctx = np.zeros(Lw, dtype=np.float32)
    dip_ctx[known] = (np.nan_to_num(dip_win[known]) - dip_a) / DIP_SCALE
    feat[:, 13] = dip_ctx
    mask_flag = (idx > a).astype(np.float32)
    feat[:, 14] = mask_flag; feat[:, 15] = gr_rel
    if field_mode:
        fld = w.field_dip[sl]; fld_a = float(w.field_dip[a])
        if not math.isnan(fld_a):
            f_ok = ~np.isnan(fld)
            rel = np.where(f_ok, fld - fld_a, 0.0)
            feat[:, 16] = np.clip(rel / DIP_SCALE, -CAND_CLIP / DIP_SCALE, CAND_CLIP / DIP_SCALE)
            sig = w.field_sig[sl]
            feat[:, 17] = np.where(f_ok & ~np.isnan(sig),
                                   np.exp(-np.nan_to_num(sig) / FIELD_SIG0), 0.0)
        # fld_a NaN（候補ゼロ坑井）→ ch16/17 とも 0 のまま = 「field 無し」
    else:
        off_a = float(w.off_dip[a])
        feat[:, 16] = np.clip((w.off_dip[sl] - off_a) / DIP_SCALE,
                              -CAND_CLIP / DIP_SCALE, CAND_CLIP / DIP_SCALE)
        feat[:, 17] = float(w.off_cov) * math.exp(-float(w.off_dist) / OFF_CONF_D0)
    Ttw = w.tw_n
    tw_idx = (np.linspace(0, Ttw - 1, tw_max).round().astype(int) if Ttw > tw_max
              else np.arange(Ttw))
    tvt_a = float(base[a - s] + dip_a)
    twf = np.zeros((len(tw_idx), TYPEWELL_DIM), dtype=np.float32)
    twf[:, 0] = w.tw_gr[tw_idx]
    twf[:, 1] = np.clip(w.tw_dgrdtvt[tw_idx] / stats["dgrdtvt_std"], -DGRDTVT_CLIP, DGRDTVT_CLIP)
    twf[:, 2] = w.tw_gr_smooth[tw_idx]
    twf[:, 3] = (w.tw_tvt[tw_idx] - tvt_a) / TVT_SCALE
    return feat, twf

def _well_az(x, y):
    return math.atan2(float(y[-1] - y[0]), float(x[-1] - x[0]))

def compute_offset_features(targets, pool, exclude_self=False,
                            dmax=OFF_DMAX, azmax=OFF_AZMAX, k=OFF_K):
    """転写特徴(ch16/17) + offset 生系列(w.off_srcs, memory 用)を付与。学習時と同一。"""
    pids = list(pool)
    if not pids: return 0
    pc = np.array([[float(pool[w].X.mean()), float(pool[w].Y.mean())] for w in pids])
    paz = np.array([_well_az(pool[w].X, pool[w].Y) for w in pids])
    n_cov = 0
    for wid, w in targets.items():
        az = _well_az(w.X, w.Y)
        ca, sa = math.cos(az), math.sin(az)
        w.u = (w.X * ca + w.Y * sa).astype(np.float32)
        d = np.hypot(pc[:, 0] - float(w.X.mean()), pc[:, 1] - float(w.Y.mean()))
        adiff = np.abs(np.degrees(paz - az)) % 360.0
        adiff = np.minimum(adiff, 360.0 - adiff)
        ok = (d < dmax) & (adiff < azmax)
        if exclude_self:
            for i, pid in enumerate(pids):
                if pid == wid: ok[i] = False
        pick = np.where(ok)[0]
        if len(pick) == 0: continue
        pick = pick[np.argsort(d[pick])][:k]
        vt_med = float(np.median(-w.X * sa + w.Y * ca))
        ests = []; srcs = []
        for rank, i in enumerate(pick):
            po = pool[pids[i]]
            uo = po.X * ca + po.Y * sa; order = np.argsort(uo)
            ests.append(np.interp(w.u, uo[order], po.dip[order]))
            uo_s = uo[order]; dip_s = po.dip[order]
            valid = ~np.isnan(dip_s)
            if valid.sum() >= 2:
                vo_s = (-po.X * sa + po.Y * ca)[order]
                srcs.append({"u": uo_s[valid].astype(np.float32),
                             "dip": dip_s[valid].astype(np.float32),
                             "gr": po.gr[order][valid].astype(np.float32),
                             "z": po.Z[order][valid].astype(np.float32),
                             "dv": (vo_s[valid] - vt_med).astype(np.float32),
                             "azcos": float(math.cos(math.radians(adiff[i]))),
                             "rank": float(rank)})
        w.off_srcs = srcs
        w.off_dip = np.nanmean(np.stack(ests), axis=0).astype(np.float32)
        w.off_dist = np.float32(d[pick[0]]); w.off_cov = np.float32(1.0)
        n_cov += 1
    return n_cov

def build_offset_memory(w, s, e, a, max_tok_per_well=OFF_TOK_PER_WELL):
    """窓ごとの offset memory トークン (T_off, OFF_MEM_DIM)。学習時 dataset.py と同一。"""
    if not w.off_srcs:
        return np.zeros((0, OFF_MEM_DIM), dtype=np.float32)
    ua = float(w.u[a])
    umin = float(w.u[s:e].min()) - OFF_U_MARGIN
    umax = float(w.u[s:e].max()) + OFF_U_MARGIN
    za = float(w.Z[a]); clip = CAND_CLIP / DIP_SCALE
    toks = []
    for src in w.off_srcs:
        u = src["u"]
        lo, hi = int(np.searchsorted(u, umin)), int(np.searchsorted(u, umax))
        if hi - lo < 2: continue
        sel = np.arange(lo, hi)
        if len(sel) > max_tok_per_well:
            sel = sel[np.linspace(0, len(sel) - 1, max_tok_per_well).round().astype(int)]
        dip_at_a = float(np.interp(ua, u, src["dip"]))
        t = np.zeros((len(sel), OFF_MEM_DIM), dtype=np.float32)
        t[:, 0] = np.clip((src["dip"][sel] - dip_at_a) / DIP_SCALE, -clip, clip)
        t[:, 1] = src["gr"][sel]
        t[:, 2] = (u[sel] - ua) / POS_SCALE
        t[:, 3] = src["dv"][sel] / POS_SCALE
        t[:, 4] = (src["z"][sel] - za) / Z_SCALE
        t[:, 5] = src["azcos"]; t[:, 6] = src["rank"] / OFF_K
        toks.append(t)
    if not toks:
        return np.zeros((0, OFF_MEM_DIM), dtype=np.float32)
    return np.concatenate(toks, axis=0)

@torch.no_grad()
def autoreg_fill(model, w, cfg, stats, device, amp_dtype, use_off, field_mode=False):
    """carry 推論。use_off=True は offset memory も構築して 6 引数で呼ぶ。
    ln は cfg.L=10240（checkpoint 内包）なので、この同じループが自然に一窓推論になる。"""
    n, ps, L = w.n, w.ps, min(cfg.L, w.n)
    cur = ps
    while cur < n:
        a = cur - 1
        known_len = min(a + 1, cfg.val_known_len)
        s = a - known_len + 1
        e = min(n, a + 1 + (L - known_len))
        feat, twf = build_window(w, s, e, a, stats, cfg.tw_max, field_mode=field_mode)
        horiz = torch.from_numpy(feat).unsqueeze(0).to(device)
        tw = torch.from_numpy(twf).unsqueeze(0).to(device)
        hpad = torch.zeros(1, feat.shape[0], dtype=torch.bool, device=device)
        tpad = torch.zeros(1, twf.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            if use_off:
                offm = build_offset_memory(w, s, e, a)
                off = torch.from_numpy(offm).unsqueeze(0).to(device)
                opad = torch.zeros(1, offm.shape[0], dtype=torch.bool, device=device)
                pred = model(horiz, tw, off, hpad, tpad, opad).float().cpu().numpy()[0]
            else:
                pred = model(horiz, tw, hpad, tpad).float().cpu().numpy()[0]
        dip_a = float(w.dip[a]) if not np.isnan(w.dip[a]) else 0.0
        seg = pred[(a + 1 - s):(e - s)] * DIP_SCALE + dip_a
        if cfg.carry_smooth and len(seg) >= 3:
            seg = pd.Series(seg).rolling(cfg.carry_smooth, center=True, min_periods=1).mean().to_numpy()
        w.dip[a + 1:e] = seg.astype(np.float32)
        cur = e


# ============ OK kriging field（o_gp/m_kriging と同一ロジック） ============
# 定数: m_kriging/validate_kriging.py + o_gp/gp_field.py と同一値
DMAX = 3000.0        # 候補坑井の最大重心距離[ft]
AZMAX = 30.0         # 方位差上限[deg]
POOL_STRIDE = 3      # 近傍坑井の点間引き
ANCHOR_EXT = 500.0   # アンカー u のはみ出し許容[ft]
DU0_EXT = 300.0      # 外挿サンプルのノイズ膨張スケール[ft]
MMAX = 24            # 1 点あたりの最大サンプル数

# バリオグラム（o_gp/variogram.json, train pool 619 坑井から推定）を埋め込み
_VG = {"n0": 0.02, "lv": 3000.0, "u_centers": [250.0, 750.0, 1500.0, 3000.0, 6000.0, 12000.0], "s2": [36.44814894266577, 143.10907913345653, 262.89227342340786, 536.6839136658984, 1143.1599609401237, 913.956480867592]}
KRG_PARAMS = {"n0": max(float(_VG["n0"]), 0.02), "lv": float(_VG["lv"]),
              "u_centers": np.array(_VG["u_centers"], dtype=np.float64),
              "s2": np.array(_VG["s2"], dtype=np.float64)}

def well_frame(w):
    az = math.atan2(float(w.Y[-1] - w.Y[0]), float(w.X[-1] - w.X[0]))
    ca, sa = math.cos(az), math.sin(az)
    return az, ca, sa


def candidates(w, pool, pc, paz, pids):
    az, ca, sa = well_frame(w)
    d = np.hypot(pc[:, 0] - float(w.X.mean()), pc[:, 1] - float(w.Y.mean()))
    adiff = np.abs(np.degrees(paz - az)) % 360.0
    adiff = np.minimum(adiff, 360.0 - adiff)
    ok = (d < DMAX) & (adiff < AZMAX)
    idx = np.where(ok)[0]
    return idx[np.argsort(d[idx])], d, ca, sa


def project_candidates(w, pool, pids, idx, ca, sa):
    """近傍坑井を対象 frame に投影し、対象点 u_t 上の (F, DV, DU) 行列を作る。

    F[t, j]  = 坑井 j の dip を u_t で補間し、アンカー u_a の自値で正規化した値。
               u 範囲外は端の値で外挿（np.interp のクランプ）— 減衰は DU 側で扱う。
    DV[t, j] = 坑井 j の側方位置 v_j(u_t) - 対象の v_t
    DU[t, j] = u_t が坑井 j の u 範囲からはみ出した距離（範囲内は 0）
    アンカー u_a は ANCHOR_EXT までのはみ出しを許容（端の値で正規化）。
    """
    ut = w.X * ca + w.Y * sa
    vt = -w.X * sa + w.Y * ca
    ua = float(ut[w.ps - 1])
    T = w.n
    F = np.full((T, len(idx)), np.nan, dtype=np.float64)
    DV = np.zeros((T, len(idx)), dtype=np.float64)
    DU = np.zeros((T, len(idx)), dtype=np.float64)
    keep = []
    for col, j in enumerate(idx):
        po = pool[pids[j]]
        uo = (po.X * ca + po.Y * sa)[::POOL_STRIDE]
        vo = (-po.X * sa + po.Y * ca)[::POOL_STRIDE]
        dp = po.dip[::POOL_STRIDE].astype(np.float64)
        valid = ~np.isnan(dp)
        if valid.sum() < 2:
            continue
        uo, vo, dp = uo[valid], vo[valid], dp[valid]
        order = np.argsort(uo)
        uo, vo, dp = uo[order], vo[order], dp[order]
        if not (uo[0] - ANCHOR_EXT <= ua <= uo[-1] + ANCHOR_EXT):
            continue                       # アンカー u が許容はみ出しも超える → 除外
        f_at_a = float(np.interp(ua, uo, dp))          # 範囲外は端の値
        F[:, col] = np.interp(ut, uo, dp) - f_at_a     # 全点埋め（端はクランプ外挿）
        DU[:, col] = np.maximum(0.0, np.maximum(uo[0] - ut, ut - uo[-1]))
        DV[:, col] = np.interp(ut, uo, vo) - vt
        keep.append(col)
    if not keep:
        return None, None, None
    return F[:, keep], DV[:, keep], DU[:, keep]


def ok_predict(F, DV, DU, u_rel, params, du0=None, mmax=MMAX):
    """点ごと ordinary kriging。返り値 (mean, var, strict_cov)。

    F/DV/DU: project_candidates の出力 (T, M)。u_rel: |u_t - u_a| (T,)。
    mean/var はアンカー相対（呼び出し側で + dip_a）。strict_cov = du==0 サンプルが
    1 本以上ある点（du0=None のとき mean は strict_cov 外で NaN）。
    """
    T, M = F.shape
    n0, lv = params["n0"], params["lv"]
    s2t = np.interp(u_rel, params["u_centers"], params["s2"])
    s2t = np.maximum(s2t, 1e-3)

    if M > mmax:                                    # |dv| 最近傍 mmax 本に選抜
        sel = np.argpartition(np.abs(DV), mmax - 1, axis=1)[:, :mmax]
        rows = np.arange(T)[:, None]
        F, DV, DU = F[rows, sel], DV[rows, sel], DU[rows, sel]
        M = mmax

    strict_cov = (DU <= 0.0).any(axis=1)
    sep = np.abs(DV[:, :, None] - DV[:, None, :])           # (T, M, M)
    C = (1.0 - n0) * np.exp(-sep / lv)
    diag = n0 + 1e-6 + (1e12 if du0 is None else 0.0) * (DU > 0)
    if du0 is not None:
        diag = diag + (DU / du0) ** 2
    C = C + np.einsum("tj,jk->tjk", diag, np.eye(M))
    c0 = (1.0 - n0) * np.exp(-np.abs(DV) / lv)              # (T, M)

    A = np.zeros((T, M + 1, M + 1))
    A[:, :M, :M] = C
    A[:, M, :M] = 1.0
    A[:, :M, M] = 1.0
    b = np.concatenate([c0, np.ones((T, 1))], axis=1)[:, :, None]
    try:
        sol = np.linalg.solve(A, b)[:, :, 0]
    except np.linalg.LinAlgError:                            # 特異系 → jitter 増しで再試行
        A[:, :M, :M] += 1e-4 * np.eye(M)
        sol = np.linalg.solve(A, b)[:, :, 0]
    lam, mu = sol[:, :M], sol[:, M]

    mean = np.einsum("tj,tj->t", lam, np.nan_to_num(F))
    var = s2t * np.maximum(1.0 - np.einsum("tj,tj->t", lam, c0) - mu, 1e-4)
    if du0 is None:
        mean = np.where(strict_cov, mean, np.nan)
        var = np.where(strict_cov, var, np.nan)
    return mean, var, strict_cov


def field_for_test(w, pool, pc, paz, pids, params, exclude_wid=None):
    """1 坑井の OK field。返り値 (oks, oke, sig)。候補ゼロなら None。"""
    idx, _d, ca, sa = candidates(w, pool, pc, paz, pids)
    if exclude_wid is not None:
        idx = np.array([j for j in idx if pids[j] != exclude_wid], dtype=int)
    if len(idx) == 0:
        return None
    F, DV, DU = project_candidates(w, pool, pids, idx, ca, sa)
    if F is None:
        return None
    ut = w.X * ca + w.Y * sa
    u_rel = np.abs(ut - float(ut[w.ps - 1]))
    dip_a = float(w.dip[w.ps - 1]) if not np.isnan(w.dip[w.ps - 1]) else 0.0
    ms, _vs, _ = ok_predict(F, DV, DU, u_rel, params, du0=None)       # strict
    me, ve, _ = ok_predict(F, DV, DU, u_rel, params, du0=DU0_EXT)     # ext
    return ((ms + dip_a).astype(np.float32),
            (me + dip_a).astype(np.float32),
            np.sqrt(ve).astype(np.float32))


# ============ 三分割 hybrid（hybrid.py と同一） ============
W_STRICT = 0.7


def three_way_hybrid(oks: np.ndarray, oke: np.ndarray,
                     ens5: np.ndarray, p: np.ndarray, ens4: np.ndarray,
                     w_strict: float = W_STRICT) -> np.ndarray:
    """1 坑井分の三分割 hybrid 予測を返す（全配列は同長, dip_resid スケール）。

    oks/oke: OK field の strict / ext 事後平均（field dump の {wid}_oks/_oke）。
    ens5/p/ens4: モデル側予測。NaN セグメント判定は oks/oke のみで行う。
    """
    oks = oks.astype(np.float64)
    oke = oke.astype(np.float64)
    ms = ~np.isnan(oks)                     # strict カバー
    me = np.isnan(oks) & ~np.isnan(oke)     # 外挿のみ
    out = ens4.astype(np.float64).copy()    # 既定 = 候補ゼロ
    out[ms] = w_strict * oks[ms] + (1.0 - w_strict) * ens5[ms]
    out[me] = p[me]
    return out


# ============ モデル & stats 読み込み(5 モデル ens: val 11.40ft) ============
# p_(field還流) + k_(offset attention) + ln(一窓 noaug) + i_ + i_s43。
# アーキは state dict から自動判定（offset_proj の有無）。p_ だけ field_mode=True。
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if device.type == "cuda" else None

def load_one(path):
    ck = torch.load(path, map_location=device)
    cfg = SimpleNamespace(**ck["cfg"])
    stats = ck["stats"]
    use_off = any(k.startswith("offset_proj") for k in ck["model"])   # アーキ自動判定
    common = dict(d_model=cfg.d_model, nhead=cfg.nhead,
                  num_encoder_layers=cfg.enc_layers, num_decoder_layers=cfg.dec_layers,
                  dim_feedforward=cfg.ffn, dropout=cfg.dropout,
                  max_len=max(cfg.L, cfg.tw_max) + 16)
    if use_off:
        m = WellOffsetTransformer(horiz_dim=HORIZ_DIM, typewell_dim=TYPEWELL_DIM,
                                  offset_dim=OFF_MEM_DIM, **common).to(device)
    else:
        m = WellDipTransformer(horiz_dim=HORIZ_DIM, typewell_dim=TYPEWELL_DIM,
                               **common).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, cfg, stats, use_off

models = []
for role, p in MODEL_FILES:
    if Path(p).exists():
        m, cfg, stats, use_off = load_one(p)
        models.append((role, m, cfg, stats, use_off, role == "p"))
        print(f"loaded [{role}]", Path(p).name,
              "(offset-mem)" if use_off else "(feat)", f"L={cfg.L}")
    else:
        print("skip missing", role, p)
assert models, "モデルが1つも読めない。MODEL_FILES を確認"
print(f"ensemble size={len(models)}, device={device}")


# ============ 近傍プール構築(全 train 坑井, dip 既知) — offset と kriging で共用 ============
def build_pool(train_dir):
    pool = {}
    for hp in sorted(train_dir.glob("*__horizontal_well.csv")):
        wid = hp.name.split("__")[0]; twp = train_dir / f"{wid}__typewell.csv"
        if not twp.exists(): continue
        df_h, _ = process_well(wid, hp, twp, {}, do_match=False)
        pool[wid] = PoolWell(df_h["X"].to_numpy(np.float32), df_h["Y"].to_numpy(np.float32),
                             df_h["Z"].to_numpy(np.float32), df_h["gr_norm"].to_numpy(np.float32),
                             df_h["dip_resid"].to_numpy(np.float32))
    return pool

pool = build_pool(TRAIN_DIR)
pids = list(pool)
pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                           float(pool[p].X[-1] - pool[p].X[0])) for p in pids])
print("pool wells:", len(pool))


# ============ test: 特徴量 + offset + OK field + 5モデル carry + 三分割 hybrid ============
test_hps = sorted(TEST_DIR.glob("*__horizontal_well.csv"))
test_ids = [p.name.split("__")[0] for p in test_hps]
store = {}
for hp in test_hps:
    wid = hp.name.split("__")[0]; twp = TEST_DIR / f"{wid}__typewell.csv"
    df_h, df_tw = process_well(wid, hp, twp, {}, do_match=True)
    store[wid] = WellArraysDF(df_h, df_tw, is_test=True)

cov = compute_offset_features(store, pool, exclude_self=True)
print(f"test wells={len(store)}  offset cov={cov}")

rows = []
n_seg = {"strict": 0, "ext-only": 0, "zero-cand": 0}
for wid in test_ids:
    w = store[wid]; ps, n = w.ps, w.n
    # --- OK kriging field（exclude_wid はローカル検証用。本番 test は id 不一致で no-op）
    res = field_for_test(w, pool, pc, paz, pids, KRG_PARAMS, exclude_wid=wid)
    if res is None:
        oks = oke = sig = np.full(n, np.nan, dtype=np.float32)
    else:
        oks, oke, sig = res
    w.field_dip = oke; w.field_sig = sig          # p_ の ch16/17 入力
    # --- 5 モデル carry
    base_dip = w.dip.copy()                        # test: 既知[:ps], 予測区間 NaN
    preds = {}
    for role, m, cfg, stats, use_off, field_mode in models:
        w.dip = base_dip.copy()
        autoreg_fill(m, w, cfg, stats, device, amp_dtype, use_off, field_mode)
        preds[role] = w.dip[ps:n].astype(np.float64).copy()
    w.dip = base_dip
    # --- 三分割 hybrid
    ens5 = np.mean(np.stack(list(preds.values())), axis=0)
    non_p = [v for r, v in preds.items() if r != "p"]
    ens4 = np.mean(np.stack(non_p), axis=0) if non_p else ens5
    p_pred = preds.get("p", ens5)
    dip_pred = three_way_hybrid(oks[ps:n], oke[ps:n], ens5, p_pred, ens4)
    ms = ~np.isnan(oks[ps:n].astype(np.float64))
    me = np.isnan(oks[ps:n].astype(np.float64)) & ~np.isnan(oke[ps:n].astype(np.float64))
    n_seg["strict"] += int(ms.sum()); n_seg["ext-only"] += int(me.sum())
    n_seg["zero-cand"] += int((~ms & ~me).sum())
    for t in range(ps, n):
        rows.append((f"{wid}_{t}", float(w.baseline[t] + dip_pred[t - ps])))

print("segment pts:", n_seg)
sub = pd.DataFrame(rows, columns=["id", "tvt"])
if SAMPLE_SUB.exists():
    sample = pd.read_csv(SAMPLE_SUB)
    sub = sample[["id"]].merge(sub, on="id", how="left")
print(f"submission rows={len(sub)}  missing tvt={int(sub['tvt'].isna().sum())}")
sub.to_csv(OUT_PATH, index=False)
print("saved ->", OUT_PATH)
sub.head()
