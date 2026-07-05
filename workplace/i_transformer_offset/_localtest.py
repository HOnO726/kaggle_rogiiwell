# === CONFIG: パス設定 ===
import os
from pathlib import Path

LOCAL = os.environ.get("SUBMIT_LOCAL", "0") == "1"
if LOCAL:
    # ローカル検証(repo データ・学習済みモデル)
    REPO = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path(".")
    DATA_ROOT = REPO / "data_rogii"
    MODEL_DIR = REPO / "workplace" / "i_transformer_offset"
    OUT_PATH  = MODEL_DIR / "submission_localtest.csv"
else:
    # Kaggle: 競技データ dir と、モデルweightsをアップしたDataset dir を指定
    DATA_ROOT = Path("/kaggle/input/CHANGE-ME-competition")   # TODO: train/ test/ sample_submission.csv を含む
    MODEL_DIR = Path("/kaggle/input/CHANGE-ME-model")         # TODO: best_model.pt, feature_stats.json
    OUT_PATH  = Path("/kaggle/working/submission.csv")

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR  = DATA_ROOT / "test"
SAMPLE_SUB = DATA_ROOT / "sample_submission.csv"
print("DATA_ROOT:", DATA_ROOT, "| exists:", DATA_ROOT.exists())
print("MODEL_DIR:", MODEL_DIR, "| exists:", MODEL_DIR.exists())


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


# ============ モデル (model.py) ============
"""model.py — dip 残差予測 Cross-Attention Transformer

horizontal を query、typewell を memory とし、cross-attention で typewell を参照しながら
各点の **window-relative dip 残差**（`dip_resid(t) - dip_resid(anchor)`）を予測する。

最終 TVT は実行側で `baseline_TVT + dip_resid(anchor) + 予測dip_rel` として復元する。

入力次元は dataset.py の HORIZ_DIM / TYPEWELL_DIM に対応。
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

class PoolWell:
    __slots__ = ("X", "Y", "dip")
    def __init__(self, X, Y, dip):
        self.X = X; self.Y = Y; self.dip = dip

def build_window(w, s, e, a, stats, tw_max):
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
    pids = list(pool)
    if not pids: return 0
    pc = np.array([[float(pool[w].X.mean()), float(pool[w].Y.mean())] for w in pids])
    paz = np.array([_well_az(pool[w].X, pool[w].Y) for w in pids])
    n_cov = 0
    for wid, w in targets.items():
        az = _well_az(w.X, w.Y)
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
        ca, sa = math.cos(az), math.sin(az); ut = w.X * ca + w.Y * sa
        ests = []
        for i in pick:
            po = pool[pids[i]]; uo = po.X * ca + po.Y * sa; order = np.argsort(uo)
            ests.append(np.interp(ut, uo[order], po.dip[order]))
        w.off_dip = np.nanmean(np.stack(ests), axis=0).astype(np.float32)
        w.off_dist = np.float32(d[pick[0]]); w.off_cov = np.float32(1.0)
        n_cov += 1
    return n_cov

@torch.no_grad()
def autoreg_fill(model, w, cfg, stats, device, amp_dtype):
    n, ps, L = w.n, w.ps, min(cfg.L, w.n)
    cur = ps
    while cur < n:
        a = cur - 1
        known_len = min(a + 1, cfg.val_known_len)
        s = a - known_len + 1
        e = min(n, a + 1 + (L - known_len))
        feat, twf = build_window(w, s, e, a, stats, cfg.tw_max)
        horiz = torch.from_numpy(feat).unsqueeze(0).to(device)
        tw = torch.from_numpy(twf).unsqueeze(0).to(device)
        hpad = torch.zeros(1, feat.shape[0], dtype=torch.bool, device=device)
        tpad = torch.zeros(1, twf.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(horiz, tw, hpad, tpad).float().cpu().numpy()[0]
        dip_a = float(w.dip[a]) if not np.isnan(w.dip[a]) else 0.0
        seg = pred[(a + 1 - s):(e - s)] * DIP_SCALE + dip_a
        if cfg.carry_smooth and len(seg) >= 3:
            seg = pd.Series(seg).rolling(cfg.carry_smooth, center=True, min_periods=1).mean().to_numpy()
        w.dip[a + 1:e] = seg.astype(np.float32)
        cur = e

def w_tier(d):   # val 最適化済み(blend_tune): 近接ほど offset を強く信頼
    return 1.0 if d < 300 else 0.7 if d < 600 else 0.4 if d < 1000 else 0.15


# ============ モデル & stats 読み込み(アンサンブル×2: val 最良) ============
# ens×2(s42+s43)が val 最良(13.57)。モデルを増やすと弱seedが足を引く(x4=13.82)ため2つに限定。
MODEL_FILES = ["best_model.pt", "best_model_s43.pt"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_dtype = torch.bfloat16 if device.type == "cuda" else None

def load_one(path):
    ck = torch.load(path, map_location=device)
    cfg = SimpleNamespace(**ck["cfg"])
    stats = ck["stats"] if "stats" in ck else json.loads((MODEL_DIR / "feature_stats.json").read_text())
    m = WellDipTransformer(horiz_dim=HORIZ_DIM, typewell_dim=TYPEWELL_DIM,
                           d_model=cfg.d_model, nhead=cfg.nhead,
                           num_encoder_layers=cfg.enc_layers, num_decoder_layers=cfg.dec_layers,
                           dim_feedforward=cfg.ffn, dropout=cfg.dropout,
                           max_len=max(cfg.L, cfg.tw_max) + 16).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, cfg, stats

models = []
for fn in MODEL_FILES:
    p = MODEL_DIR / fn
    if p.exists():
        models.append(load_one(p)); print("loaded", fn)
    else:
        print("skip missing", fn)
assert models, "モデルが1つも読めない。MODEL_DIR を確認"
STATS = models[0][2]   # 窓/offset パラメータは共通
print(f"ensemble size={len(models)}, device={device}")


# ============ offset プール構築(全 train 坑井, dip 既知) ============
def build_pool(train_dir):
    pool = {}
    for hp in sorted(train_dir.glob("*__horizontal_well.csv")):
        wid = hp.name.split("__")[0]; twp = train_dir / f"{wid}__typewell.csv"
        if not twp.exists(): continue
        df_h, _ = process_well(wid, hp, twp, {}, do_match=False)
        pool[wid] = PoolWell(df_h["X"].to_numpy(np.float32), df_h["Y"].to_numpy(np.float32),
                             df_h["dip_resid"].to_numpy(np.float32))
    return pool

pool = build_pool(TRAIN_DIR)
print("offset pool wells:", len(pool))


# ============ test 特徴量生成 + offset + 推論 + tier ブレンド ============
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
for wid in test_ids:
    w = store[wid]; ps, n = w.ps, w.n
    base_dip = w.dip.copy()                                   # test: 既知[:ps], 予測区間 NaN
    preds = []
    for (m, cfg, stats) in models:                            # アンサンブル: 各モデルで carry
        w.dip = base_dip.copy()
        autoreg_fill(m, w, cfg, stats, device, amp_dtype)
        preds.append(w.dip[ps:n].copy())
    w.dip = base_dip
    dip = base_dip.copy()
    dip[ps:n] = np.mean(np.stack(preds), axis=0)              # dip 平均
    if float(w.off_cov) > 0.5:                                # 距離 tier offset ブレンド
        off_anch = w.off_dip - w.off_dip[ps - 1] + dip[ps - 1]
        wt = w_tier(float(w.off_dist))
        dip[ps:n] = (1 - wt) * dip[ps:n] + wt * off_anch[ps:n]
    for t in range(ps, n):
        rows.append((f"{wid}_{t}", float(w.baseline[t] + dip[t])))

sub = pd.DataFrame(rows, columns=["id", "tvt"])
if SAMPLE_SUB.exists():
    sample = pd.read_csv(SAMPLE_SUB)
    sub = sample[["id"]].merge(sub, on="id", how="left")
print(f"submission rows={len(sub)}  missing tvt={int(sub['tvt'].isna().sum())}")
sub.to_csv(OUT_PATH, index=False)
print("saved ->", OUT_PATH)
sub.head()
