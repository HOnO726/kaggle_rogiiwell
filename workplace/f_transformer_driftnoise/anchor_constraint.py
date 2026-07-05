"""anchor_constraint.py — typewell 絶対 TVT へのソフトアンカー拘束（推論後補正, 再学習不要）

観察(validate_gr_smooth): 急傾斜坑井は GR マッチ由来 dip が「形」は高相関(r~0.9)だが
モデル carry は低周波がドリフトする。センサ融合の発想で
  corrected = model_dip + λ * lowpass( tw_anchor_dip - model_dip )
とし、モデルの高周波(形)は残しつつ低周波レベルを typewell 絶対マッチへ引き戻す。

tw_anchor_dip = robust nn dip (nn1,nn2 voting の rolling median) をアンカーで整列。
lowpass は長窓移動平均（長期ドリフトだけ補正、局所ノイズは通さない）。

f_ の best_model.pt で全 val 坑井を baseline autoreg と比較。効けば「ソフトアンカー拘束」
は有効（推論のみで無料の改善、将来は補助損失として学習に組み込みも可）。

実行:
  cd f_transformer_driftnoise && uv run python anchor_constraint.py           # 既定グリッド
  uv run python anchor_constraint.py --limit 40
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import build_window, preload_wells
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "best_model.pt"
VAL_SPLIT_PATH = HERE / "val_wells.json"


def cfg_from_ckpt(d):
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


def rmean(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def rmedian(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=max(3, w // 5)).median().bfill().ffill().to_numpy()


@torch.no_grad()
def model_carry_dip(model, w, cfg, stats, device, amp_dtype):
    """f_ carry で予測区間を埋めた dip 全体(既知区間は真値)を返す。非破壊。"""
    true_dip = w.dip.copy()
    work = true_dip.copy(); work[w.ps:] = np.nan
    saved = w.dip; w.dip = work
    try:
        autoreg_fill(model, w, cfg, stats, device, amp_dtype)
        md = w.dip.copy()
    finally:
        w.dip = saved
    return md, true_dip


def evaluate(model, store, stats, cfg, device, amp_dtype, well_ids,
             lam=0.0, w_med=151, w_lp=601):
    """lam=0 は baseline(補正なし)。per-well RMSE(ft) を返す。"""
    per_well = []
    for wid in well_ids:
        w = store[wid]
        if w.n - w.ps < 1:
            continue
        md, true_dip = model_carry_dip(model, w, cfg, stats, device, amp_dtype)
        ps, n, a = w.ps, w.n, w.ps - 1
        if lam > 0.0:
            tw = 0.5 * (w.nn1 + w.nn2) - w.baseline           # 絶対 typewell マッチ dip
            tw_med = rmedian(tw, w_med)
            tw_al = tw_med - tw_med[a] + true_dip[a]           # アンカーで整列
            resid_lp = rmean(tw_al - md, w_lp)                 # 低周波のドリフト差
            pred = md + lam * resid_lp
        else:
            pred = md
        gt = true_dip[ps:n]; pr = pred[ps:n]
        valid = ~np.isnan(gt)
        if not valid.any():
            continue
        d = pr[valid] - gt[valid]
        per_well.append((wid, math.sqrt(float(np.mean(d * d))), int(valid.sum())))
    return per_well


def ptw(pw):
    if not pw:
        return float("nan"), float("nan")
    r = np.array([x[1] for x in pw]); wn = np.array([x[2] for x in pw], float)
    return math.sqrt(float(np.sum(wn * r * r) / np.sum(wn))), float(np.median(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = cfg_from_ckpt(ckpt["cfg"]); stats = ckpt["stats"]
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    model = build_model(cfg, device); model.load_state_dict(ckpt["model"]); model.eval()
    print(f"f_ ckpt best(48w)={ckpt.get('val_rmse'):.2f}ft")

    val_ids = json.loads(VAL_SPLIT_PATH.read_text())["val"]
    if args.limit:
        val_ids = val_ids[:args.limit]
    store = preload_wells(val_ids, "train")
    eval_ids = [wid for wid in sorted(store) if store[wid].n - store[wid].ps >= 1]
    print(f"val wells={len(eval_ids)}\n")

    base_pw = evaluate(model, store, stats, cfg, device, amp_dtype, eval_ids, lam=0.0)
    b_ptw, b_med = ptw(base_pw)
    print(f"{'config':>28} {'pt-weighted':>12} {'median-well':>12}")
    print(f"{'baseline (no anchor)':>28} {b_ptw:12.2f} {b_med:12.2f}")

    grid = [(lam, wm, wlp) for lam in (0.3, 0.5, 0.7)
            for wm in (151,) for wlp in (401, 801)]
    best = (None, b_ptw, base_pw)
    for lam, wm, wlp in grid:
        pw = evaluate(model, store, stats, cfg, device, amp_dtype, eval_ids,
                      lam=lam, w_med=wm, w_lp=wlp)
        p, md = ptw(pw)
        mark = " *" if p < best[1] else ""
        if p < best[1]:
            best = ((lam, wm, wlp), p, pw)
        print(f"{'lam=%.1f wm=%d wlp=%d' % (lam, wm, wlp):>28} {p:12.2f} {md:12.2f}{mark}")

    print(f"\nbest: {best[0]}  pt-weighted={best[1]:.2f}ft  (baseline {b_ptw:.2f}, Δ={best[1]-b_ptw:+.2f})")
    if best[0] is not None:
        bmap = {x[0]: x[1] for x in base_pw}
        # 改善/悪化の大きい坑井
        deltas = sorted(best[2], key=lambda x: x[1] - bmap.get(x[0], x[1]))
        print("\n最も改善した坑井 (corrected vs baseline):")
        for wid, r, npred in deltas[:6]:
            print(f"  {wid}  {bmap[wid]:7.2f} -> {r:7.2f}  (Δ{r-bmap[wid]:+.1f})  n={npred}")
        print("最も悪化した坑井:")
        for wid, r, npred in deltas[-6:]:
            print(f"  {wid}  {bmap[wid]:7.2f} -> {r:7.2f}  (Δ{r-bmap[wid]:+.1f})  n={npred}")


if __name__ == "__main__":
    main()
