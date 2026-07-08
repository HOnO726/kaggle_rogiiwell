"""build_nb.py — Kaggle 提出用 notebook (submission.ipynb) を生成するビルダー（p_ 版）

構成 = **val 最良 11.40ft**: 三分割 hybrid（hybrid.py）
  strict 点   : 0.7·OK_strict + 0.3·(p+k+ln+i+i43)/5
  外挿のみ点  : p 単独
  候補ゼロ点  : (k+ln+i+i43)/4
旧 k_ 版（3 モデル + tier×0.5, 13.39ft）からの差分:
  + p_（field 還流モデル。ch16/17 = OK field、それを notebook 内で計算して与える）
  + ln（l_ noaug。cfg.L=10240 が checkpoint 内包 → carry ループが自然に一窓になる）
  + OK kriging field の in-notebook 計算（variogram 埋め込み・pool=全 train）
  − tier ブレンド（field が完全上位互換のため廃止）

Kaggle 環境には生データしか無く実 test は非公開なので、notebook は
  生データ → 特徴量生成(e00と同一) → offset プール(全train) → OK field 計算
  → 5モデル carry → 三分割 hybrid → submission
まで自己完結する。ローカル検証用に _localtest.py も出力する(SUBMIT_LOCAL=1)。

ロジックの正本からビルド時に抽出するもの（二重管理を避ける）:
  - 特徴量生成: i_ build_nb.py の CELL_FEATURES
  - モデル: model.py（= k_ と同一）+ i_ の WellDipTransformer
  - OK kriging: m_kriging/validate_kriging.py（candidates/project_candidates）
                + o_gp/gp_field.py（ok_predict）+ o_gp/variogram.json（パラメータ）
  - field 計算: make_field_dump_test.py（field_for_test）
  - ブレンド: hybrid.py（three_way_hybrid）

生成: cd p_field_reflux && uv run python build_nb.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
I_DIR = HERE.parent / "i_transformer_offset"
M_DIR = HERE.parent / "m_kriging"
O_DIR = HERE.parent / "o_gp"

# ---------------------------------------------------------------------------
# 各セルのソース
# ---------------------------------------------------------------------------
CELL_MD_TITLE = """\
# ROGII Wellbore Geology — 提出 notebook (OK kriging field + 5モデル ens + 三分割 hybrid)

生データから特徴量生成 → 近傍 train 坑井を **offset memory / OK kriging field / 出力
hybrid** の3層で使い、Cross-Attention Transformer ×5 と OK field の三分割 hybrid で
TVT を予測する自己完結ノートブック。val 11.40ft（旧構成 13.39ft）。

**事前準備**: 5 つの weights を Kaggle Dataset にアップし `MODEL_DIR` を設定すること:
  - `p_best_model.pt`   = p_field_reflux/best_model.pt（リネームして上げる）
  - `k_best_model.pt`   = k_offset_attention/best_model.pt
  - `ln_best_model.pt`  = l_transformer_onewindow/best_model_noaug.pt
  - `i_best_model.pt`   = i_transformer_offset/best_model.pt
  - `i_best_model_s43.pt` = i_transformer_offset/best_model_s43.pt
(stats は各 .pt に内包。欠けたファイルはスキップされ、残りで動く。
 p_ が欠けた場合の外挿のみ点は ens5 で代替される。)
"""

CELL_CONFIG = '''\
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
'''

CELL_IMPORTS = '''\
import json, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from types import SimpleNamespace
'''

# --- 特徴量生成: i_ の notebook セルと同一（e00 と同一ロジック）を再利用 ---
_I_NB_SRC = (I_DIR / "build_nb.py").read_text()
_m = re.search(r"CELL_FEATURES = '''\\\n(.*?)'''", _I_NB_SRC, re.S)
assert _m, "i_ build_nb.py から CELL_FEATURES を抽出できない"
CELL_FEATURES = _m.group(1)

# --- モデル: model.py（= k_ と同一。PositionalEncoding + WellOffsetTransformer）
#     + i_ の model.py から WellDipTransformer クラスのみ ---
def _strip_imports(src: str) -> str:
    return "\n".join(l for l in src.splitlines()
                     if not l.startswith(("from __future__", "import math", "import torch",
                                          "import torch.nn")))

_P_MODEL = _strip_imports((HERE / "model.py").read_text())
_I_MODEL = _strip_imports((I_DIR / "model.py").read_text())
_i_cls = _I_MODEL[_I_MODEL.index("class WellDipTransformer"):]
CELL_MODEL = ("# ============ モデル (model.py [=k_] + i_ の WellDipTransformer) ============\n"
              + _P_MODEL + "\n\n" + _i_cls)

# --- dataset 定数 + build_window(field_mode 対応) + offset(特徴+memory) + autoreg_fill ---
CELL_CORE = '''\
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
'''

# --- OK kriging field + 三分割 hybrid（正本ファイルからビルド時に抽出） ---
_VK_SRC = (M_DIR / "validate_kriging.py").read_text()
_krig_fns = _VK_SRC[_VK_SRC.index("def well_frame"):_VK_SRC.index("\ndef predict")]

_GP_SRC = (O_DIR / "gp_field.py").read_text()
_ok_fn = _GP_SRC[_GP_SRC.index("def ok_predict"):].rstrip() + "\n"

_FD_SRC = (HERE / "make_field_dump_test.py").read_text()
_ff_fn = _FD_SRC[_FD_SRC.index("def field_for_test"):_FD_SRC.index("\ndef main")]

_HY_SRC = (HERE / "hybrid.py").read_text()
_hy_fn = _HY_SRC[_HY_SRC.index("W_STRICT"):_HY_SRC.index("# ------")].rstrip() + "\n"

_vg = json.loads((O_DIR / "variogram.json").read_text())
_VG_LIT = json.dumps({k: _vg[k] for k in ("n0", "lv", "u_centers", "s2")})

CELL_KRIGING = f'''\
# ============ OK kriging field（o_gp/m_kriging と同一ロジック） ============
# 定数: m_kriging/validate_kriging.py + o_gp/gp_field.py と同一値
DMAX = 3000.0        # 候補坑井の最大重心距離[ft]
AZMAX = 30.0         # 方位差上限[deg]
POOL_STRIDE = 3      # 近傍坑井の点間引き
ANCHOR_EXT = 500.0   # アンカー u のはみ出し許容[ft]
DU0_EXT = 300.0      # 外挿サンプルのノイズ膨張スケール[ft]
MMAX = 24            # 1 点あたりの最大サンプル数

# バリオグラム（o_gp/variogram.json, train pool 619 坑井から推定）を埋め込み
_VG = {_VG_LIT}
KRG_PARAMS = {{"n0": max(float(_VG["n0"]), 0.02), "lv": float(_VG["lv"]),
              "u_centers": np.array(_VG["u_centers"], dtype=np.float64),
              "s2": np.array(_VG["s2"], dtype=np.float64)}}

{_krig_fns}
{_ok_fn}

{_ff_fn}
# ============ 三分割 hybrid（hybrid.py と同一） ============
{_hy_fn}'''

CELL_LOADMODEL = '''\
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
'''

CELL_POOL = '''\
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
'''

CELL_INFER = '''\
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
'''

CELLS = [
    ("markdown", CELL_MD_TITLE),
    ("code", CELL_CONFIG),
    ("code", CELL_IMPORTS),
    ("code", CELL_FEATURES),
    ("code", CELL_MODEL),
    ("code", CELL_CORE),
    ("code", CELL_KRIGING),
    ("code", CELL_LOADMODEL),
    ("code", CELL_POOL),
    ("code", CELL_INFER),
]


def make_cell(kind, src):
    base = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        base["outputs"] = []; base["execution_count"] = None
    return base


def main():
    nb = {
        "cells": [make_cell(k, s) for k, s in CELLS],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    nb_path = HERE / "submission.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("wrote", nb_path)

    # ローカル検証用 .py (コードセルを連結)
    py = "\n\n".join(s for k, s in CELLS if k == "code")
    (HERE / "_localtest.py").write_text(py)
    print("wrote", HERE / "_localtest.py")


if __name__ == "__main__":
    main()
