"""visualize_worst.py — 最悪坑井の予測 vs 正解を可視化（B-4 診断）

best_model.pt で各坑井の dip を 2 通り推論し、正解と重ねて描く:
  - carry : 本番形の自己回帰スライド（誤差累積あり）
  - tf    : PS をアンカーにした 1 窓 teacher forcing（累積なし＝上限性能）

パネル（x 軸＝点インデックス, PS と窓境界を縦線で表示）:
  (1) 絶対 TVT     : true / carry / tf / baseline
  (2) dip 残差     : true / carry / tf（ターゲットそのもの。誤差が見える）
  (3) GR(horizontal) と gr_missing 帯（GR 欠損が予測難に効くか）

実行:
  cd f_transformer_driftnoise && uv run python visualize_worst.py
  uv run python visualize_worst.py --wells 708caea9 fb03ae90
出力: f_transformer_driftnoise/worst_viz/{wid}.png
"""
from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import DIP_SCALE, build_window, preload_wells
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "best_model.pt"
OUT_DIR = HERE / "worst_viz"

# 全 val 診断で carry RMSE が大きかった坑井（diagnose.py より）
DEFAULT_WELLS = ["708caea9", "6767c111", "727a3a10", "fb03ae90",
                 "807f0298", "d7eb0be8", "9c350a6a", "bffe3082"]


def cfg_from_ckpt(d: dict) -> Config:
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


@torch.no_grad()
def carry_predict(model, w, cfg, stats, device, amp_dtype):
    """予測区間を NaN にして carry 推論し、埋めた dip 全体を返す。窓境界も返す。"""
    true_dip = w.dip.copy()
    work = true_dip.copy()
    work[w.ps:] = np.nan
    saved = w.dip
    w.dip = work
    bounds = []
    # autoreg_fill と同じ窓割りを記録するため簡易再実装（描画用）
    n, ps, L = w.n, w.ps, min(cfg.L, w.n)
    cur = ps
    try:
        while cur < n:
            a = cur - 1
            known_len = min(a + 1, cfg.val_known_len)
            s = a - known_len + 1
            e = min(n, a + 1 + (L - known_len))
            bounds.append((s, a, e))
            cur = e
        w.dip = work  # reset (bounds loop は work を変えていない)
        autoreg_fill(model, w, cfg, stats, device, amp_dtype)
        carry = w.dip.copy()
    finally:
        w.dip = saved
    return carry, bounds


@torch.no_grad()
def tf_predict(model, w, cfg, stats, device, amp_dtype):
    """PS アンカーで 1 窓 teacher forcing。予測区間の dip を返す（窓外は NaN）。"""
    a = w.ps - 1
    known_len = min(w.ps, cfg.val_known_len)
    s = a - known_len + 1
    pred_len = min(w.n - (a + 1), cfg.L - known_len)
    e = a + 1 + pred_len
    feat, twf, _, _ = build_window(w, s, e, a, stats, cfg.tw_max)
    horiz = torch.from_numpy(feat).unsqueeze(0).to(device)
    tw = torch.from_numpy(twf).unsqueeze(0).to(device)
    hpad = torch.zeros(1, feat.shape[0], dtype=torch.bool, device=device)
    tpad = torch.zeros(1, twf.shape[0], dtype=torch.bool, device=device)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        pred = model(horiz, tw, hpad, tpad).float().cpu().numpy()[0]
    dip_a = float(w.dip[a]) if not np.isnan(w.dip[a]) else 0.0
    out = np.full(w.n, np.nan, dtype=np.float32)
    out[a + 1:e] = pred[(a + 1 - s):(e - s)] * DIP_SCALE + dip_a
    return out, (s, a, e)


def rmse(a, b):
    d = a - b
    d = d[~np.isnan(d)]
    return float(np.sqrt(np.mean(d * d))) if len(d) else float("nan")


def plot_well(wid, w, carry, bounds, tf, stats):
    ps, n = w.ps, w.n
    idx = np.arange(n)
    true_dip = w.dip
    base = w.baseline

    car_rmse = rmse(carry[ps:n], true_dip[ps:n])
    tf_rmse = rmse(tf[ps:n], true_dip[ps:n])

    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                           gridspec_kw={"height_ratios": [3, 3, 1.4]})

    # (1) 絶対 TVT
    ax[0].plot(idx, base + true_dip, color="k", lw=1.4, label="true TVT")
    ax[0].plot(idx, base + carry, color="tab:red", lw=1.2, alpha=0.9,
               label=f"carry pred (rmse={car_rmse:.1f})")
    ax[0].plot(idx, base + tf, color="tab:green", lw=1.2, alpha=0.9,
               label=f"tf pred (rmse={tf_rmse:.1f})")
    ax[0].plot(idx, base, color="tab:gray", ls=":", lw=1.0, alpha=0.7, label="baseline_TVT")
    ax[0].invert_yaxis()
    ax[0].set_ylabel("TVT (ft)")
    ax[0].legend(loc="best", fontsize=8)
    ax[0].set_title(f"{wid}  n={n}  ps={ps}  pred_len={n-ps}  "
                    f"|  carry={car_rmse:.1f}ft  tf={tf_rmse:.1f}ft")

    # (2) dip 残差（ターゲット）
    ax[1].plot(idx, true_dip, color="k", lw=1.4, label="true dip_resid")
    ax[1].plot(idx, carry, color="tab:red", lw=1.2, alpha=0.9, label="carry")
    ax[1].plot(idx, tf, color="tab:green", lw=1.2, alpha=0.9, label="tf")
    ax[1].axhline(0, color="gray", lw=0.6, alpha=0.5)
    ax[1].set_ylabel("dip_resid (ft)")
    ax[1].legend(loc="best", fontsize=8)

    # (3) GR + 欠損帯
    ax[2].plot(idx, w.gr_norm, color="tab:blue", lw=0.7, label="gr_norm")
    miss = w.gr_missing > 0.5
    ax[2].fill_between(idx, w.gr_norm.min(), w.gr_norm.max(), where=miss,
                       color="orange", alpha=0.25, step="mid", label="gr_missing")
    ax[2].set_ylabel("gr_norm")
    ax[2].set_xlabel("point index")
    ax[2].legend(loc="best", fontsize=8)

    # PS と carry 窓境界
    for a_ in ax:
        a_.axvline(ps, color="red", ls="--", lw=1.2, alpha=0.8)
        for (_, _, e) in bounds:
            if ps < e < n:
                a_.axvline(e, color="purple", ls=":", lw=1.0, alpha=0.6)

    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"{wid}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out, car_rmse, tf_rmse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", nargs="*", default=DEFAULT_WELLS)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = cfg_from_ckpt(ckpt["cfg"])
    stats = ckpt["stats"]
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    store = preload_wells(args.wells, "train")
    for wid in args.wells:
        if wid not in store:
            print(f"[skip] {wid} 読み込み失敗")
            continue
        w = store[wid]
        carry, bounds = carry_predict(model, w, cfg, stats, device, amp_dtype)
        tf, _ = tf_predict(model, w, cfg, stats, device, amp_dtype)
        out, cr, tr = plot_well(wid, w, carry, bounds, tf, stats)
        print(f"{wid}: carry={cr:6.2f}ft  tf={tr:6.2f}ft  n_windows={len(bounds)}  -> {out}")


if __name__ == "__main__":
    main()
