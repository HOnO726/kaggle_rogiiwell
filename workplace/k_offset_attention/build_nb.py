"""build_nb.py — Kaggle 提出用 notebook (submission.ipynb) を生成するビルダー（k_ 版）

構成 = **val 最良 13.39ft**: k_(offset attention) + i_ + i_s43 の 3 モデル等重み平均
+ 距離ティア offset ブレンド（重み ×0.5 — k_ が offset を学習済みのため半減が最適）。

Kaggle 環境には生データしか無く実 test は非公開なので、notebook は
  生データ → 特徴量生成(e00と同一) → offset プール(全train) → 3モデル carry 平均
  → tier×0.5 ブレンド → submission
まで自己完結する。ローカル検証用に _localtest.py も出力する(SUBMIT_LOCAL=1)。

生成: cd k_offset_attention && uv run python build_nb.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
I_DIR = HERE.parent / "i_transformer_offset"

# ---------------------------------------------------------------------------
# 各セルのソース
# ---------------------------------------------------------------------------
CELL_MD_TITLE = """\
# ROGII Wellbore Geology — 提出 notebook (offset attention + 異アーキ ens + tier blend)

生データから特徴量生成 → 近傍 offset well を **memory トークン（k_）/ 転写特徴（i_/k_）/
出力ブレンド** の3層で使い、Cross-Attention Transformer ×3 の平均で TVT を予測する
自己完結ノートブック。val 13.39ft（旧構成 13.54ft）。

**事前準備**: 3 つの weights を Kaggle Dataset にアップし `MODEL_DIR` を設定すること:
  - `k_best_model.pt`  = k_offset_attention/best_model.pt（リネームして上げる）
  - `i_best_model.pt`  = i_transformer_offset/best_model.pt
  - `i_best_model_s43.pt` = i_transformer_offset/best_model_s43.pt
(stats は各 .pt に内包。欠けたファイルはスキップされ、残りで動く。)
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
    K_DIR = REPO / "workplace" / "k_offset_attention"
    I_DIR = REPO / "workplace" / "i_transformer_offset"
    MODEL_FILES = [K_DIR / "best_model.pt",          # k_ (offset attention)
                   I_DIR / "best_model.pt",          # i_ (offset 特徴)
                   I_DIR / "best_model_s43.pt"]      # i_ seed43
    OUT_PATH = K_DIR / "submission_localtest.csv"
else:
    # Kaggle: 競技データ dir と、モデルweightsをアップしたDataset dir を指定
    DATA_ROOT = Path("/kaggle/input/CHANGE-ME-competition")   # TODO: train/ test/ sample_submission.csv を含む
    MODEL_DIR = Path("/kaggle/input/CHANGE-ME-model")         # TODO: 下の 3 ファイルを含む
    MODEL_FILES = [MODEL_DIR / "k_best_model.pt",
                   MODEL_DIR / "i_best_model.pt",
                   MODEL_DIR / "i_best_model_s43.pt"]
    OUT_PATH = Path("/kaggle/working/submission.csv")

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR  = DATA_ROOT / "test"
SAMPLE_SUB = DATA_ROOT / "sample_submission.csv"
print("DATA_ROOT:", DATA_ROOT, "| exists:", DATA_ROOT.exists())
for p in MODEL_FILES:
    print("model:", p, "| exists:", p.exists())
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
import re as _re
_I_NB_SRC = (I_DIR / "build_nb.py").read_text()
_m = _re.search(r"CELL_FEATURES = '''\\\n(.*?)'''", _I_NB_SRC, _re.S)
assert _m, "i_ build_nb.py から CELL_FEATURES を抽出できない"
CELL_FEATURES = _m.group(1)

# --- モデル: k_ の model.py（PositionalEncoding + WellOffsetTransformer）
#     + i_ の model.py から WellDipTransformer クラスのみ ---
def _strip_imports(src: str) -> str:
    return "\n".join(l for l in src.splitlines()
                     if not l.startswith(("from __future__", "import math", "import torch",
                                          "import torch.nn")))

_K_MODEL = _strip_imports((HERE / "model.py").read_text())
_I_MODEL = _strip_imports((I_DIR / "model.py").read_text())
# i_ からは WellDipTransformer 定義だけ（PositionalEncoding は k_ と重複）
_i_cls = _I_MODEL[_I_MODEL.index("class WellDipTransformer"):]
CELL_MODEL = ("# ============ モデル (k_/model.py + i_ の WellDipTransformer) ============\n"
              + _K_MODEL + "\n\n" + _i_cls)

# --- dataset 定数 + build_window + offset(特徴+memory) + autoreg_fill ---
CELL_CORE = '''\
# ============ 正規化定数 / ネットワーク入力次元 ============
HORIZ_DIM = 18; TYPEWELL_DIM = 4
GR_REL_TAU = 8.0
POS_SCALE = 1000.0; Z_SCALE = 100.0; TVT_SCALE = 1000.0; DIP_SCALE = 100.0
CAND_CLIP = 500.0; DGRDTVT_CLIP = 8.0
OFF_DMAX = 1500.0; OFF_AZMAX = 30.0; OFF_K = 3; OFF_CONF_D0 = 500.0
OFF_MEM_DIM = 7; OFF_TOK_PER_WELL = 512; OFF_U_MARGIN = 500.0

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
        self.u = None; self.off_srcs = []          # offset memory 用（k_）

class PoolWell:
    __slots__ = ("X", "Y", "Z", "gr", "dip")
    def __init__(self, X, Y, Z, gr, dip):
        self.X = X; self.Y = Y; self.Z = Z; self.gr = gr; self.dip = dip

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
    """転写特徴(ch16/17) + offset 生系列(w.off_srcs, k_ の memory 用)を付与。学習時と同一。"""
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
def autoreg_fill(model, w, cfg, stats, device, amp_dtype, use_off):
    """carry 推論。use_off=True (k_) は offset memory も構築して 6 引数で呼ぶ。"""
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

TIER_SCALE = 0.5   # k_ 入り ens では tier 重み半減が最適(ensemble_eval: 13.39)
def w_tier(d):
    return (1.0 if d < 300 else 0.7 if d < 600 else 0.4 if d < 1000 else 0.15) * TIER_SCALE
'''

CELL_LOADMODEL = '''\
# ============ モデル & stats 読み込み(異アーキ ens×3: val 13.39ft) ============
# k_(offset attention) + i_ + i_s43 の等重み。k_s43 は弱く足すと悪化(ensemble_eval)。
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
for p in MODEL_FILES:
    if Path(p).exists():
        models.append(load_one(p)); print("loaded", Path(p).name,
                                           "(offset-mem)" if models[-1][3] else "(feat)")
    else:
        print("skip missing", p)
assert models, "モデルが1つも読めない。MODEL_FILES を確認"
print(f"ensemble size={len(models)}, device={device}")
'''

CELL_POOL = '''\
# ============ offset プール構築(全 train 坑井, dip 既知) ============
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
print("offset pool wells:", len(pool))
'''

CELL_INFER = '''\
# ============ test 特徴量生成 + offset + 3モデル平均 + tier×0.5 ブレンド ============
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
    for (m, cfg, stats, use_off) in models:                   # アンサンブル: 各モデルで carry
        w.dip = base_dip.copy()
        autoreg_fill(m, w, cfg, stats, device, amp_dtype, use_off)
        preds.append(w.dip[ps:n].copy())
    w.dip = base_dip
    dip = base_dip.copy()
    dip[ps:n] = np.mean(np.stack(preds), axis=0)              # dip 等重み平均
    if float(w.off_cov) > 0.5:                                # 距離 tier×0.5 offset ブレンド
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
'''

CELLS = [
    ("markdown", CELL_MD_TITLE),
    ("code", CELL_CONFIG),
    ("code", CELL_IMPORTS),
    ("code", CELL_FEATURES),
    ("code", CELL_MODEL),
    ("code", CELL_CORE),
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
