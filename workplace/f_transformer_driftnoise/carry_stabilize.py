"""carry_stabilize.py — carry 累積(exposure bias)を推論側で抑える（再学習不要）

現行 autoreg_fill は窓を非オーバーラップでスライドし、各窓のアンカーを直前窓の
末尾予測に固定する。視覚化(worst_viz)で、窓境界で予測が平坦化/不連続ジャンプし、
1窓の予測ミスが次窓アンカーに焼き付いて累積する様子が見えた。

対策: **窓オーバーラップ＋距離テーパー・ブレンド**
  - アンカーを stride 刻みで進める（stride < 予測長 P でオーバーラップ）。
  - 各点は複数窓から予測されるので、アンカーからの距離で減衰する重み
    w=exp(-(dist)/tau) で加重平均。近いアンカーの予測ほど信頼（累積誤差小）。
  - 単一の外れ値アンカーが次窓全体を汚す事故と、境界の不連続を消す。

f_ の best_model.pt をそのまま使い、全 val 坑井で baseline autoreg と比較する。

実行:
  cd f_transformer_driftnoise && uv run python carry_stabilize.py
  uv run python carry_stabilize.py --grid   # stride/tau グリッド探索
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

from dataset import DIP_SCALE, build_window, preload_wells
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "best_model.pt"
VAL_SPLIT_PATH = HERE / "val_wells.json"


def cfg_from_ckpt(d: dict) -> Config:
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


@torch.no_grad()
def overlap_autoreg_fill(model, w, cfg, stats, device, amp_dtype,
                         stride: int, tau: float):
    """オーバーラップ＋距離テーパー・ブレンドで w.dip[ps:] を埋める（破壊的）。

    committed_upto までを確定値として w.dip に書き（次窓の既知文脈に使う）、
    未確定点は acc/wsum に加重累積して、確定時に加重平均で書き出す。
    """
    n, ps, L = w.n, w.ps, min(cfg.L, w.n)
    acc = np.zeros(n, dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    committed_upto = ps - 1
    while committed_upto < n - 1:
        a = committed_upto
        known_len = min(a + 1, cfg.val_known_len)
        s = a - known_len + 1
        e = min(n, a + 1 + (L - known_len))
        feat, twf, _, _ = build_window(w, s, e, a, stats, cfg.tw_max)
        horiz = torch.from_numpy(feat).unsqueeze(0).to(device)
        tw = torch.from_numpy(twf).unsqueeze(0).to(device)
        hpad = torch.zeros(1, feat.shape[0], dtype=torch.bool, device=device)
        tpad = torch.zeros(1, twf.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(horiz, tw, hpad, tpad).float().cpu().numpy()[0]
        dip_a = float(w.dip[a]) if not np.isnan(w.dip[a]) else 0.0
        jj = np.arange(a + 1, e)
        seg_abs = pred[(a + 1 - s):(e - s)] * DIP_SCALE + dip_a
        wt = np.exp(-(jj - (a + 1)) / tau)              # アンカー近傍ほど高信頼
        acc[a + 1:e] += wt * seg_abs
        wsum[a + 1:e] += wt
        # 予測済み範囲 (a, e-1] 内で、stride 分だけ確定させる
        target = min(a + stride, e - 1, n - 1)
        fin = slice(committed_upto + 1, target + 1)
        w.dip[fin] = (acc[fin] / np.maximum(wsum[fin], 1e-9)).astype(np.float32)
        committed_upto = target


@torch.no_grad()
def evaluate(model, store, stats, cfg, device, amp_dtype, well_ids, fill_fn):
    """fill_fn(model,w,...) で埋め、予測区間の per-well RMSE(ft) と点数を返す。"""
    model.eval()
    per_well = []
    for wid in well_ids:
        w = store[wid]
        if w.n - w.ps < 1:
            continue
        true_dip = w.dip.copy()
        work = true_dip.copy()
        work[w.ps:] = np.nan
        saved = w.dip
        w.dip = work
        try:
            fill_fn(model, w)
            pr = w.dip[w.ps:w.n]; gt = true_dip[w.ps:w.n]
            valid = ~np.isnan(gt)
            if not valid.any():
                continue
            d = pr[valid] - gt[valid]
            per_well.append((wid, math.sqrt(float(np.mean(d * d))), int(valid.sum())))
        finally:
            w.dip = saved
    return per_well


def ptw(per_well):
    """点数加重 RMSE と median-well RMSE。"""
    if not per_well:
        return float("nan"), float("nan")
    r = np.array([x[1] for x in per_well]); wn = np.array([x[2] for x in per_well], float)
    return math.sqrt(float(np.sum(wn * r * r) / np.sum(wn))), float(np.median(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = cfg_from_ckpt(ckpt["cfg"])
    stats = ckpt["stats"]
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"device={device}  f_ ckpt best(48w)={ckpt.get('val_rmse'):.2f}ft")

    val_ids = json.loads(VAL_SPLIT_PATH.read_text())["val"]
    if args.limit:
        val_ids = val_ids[:args.limit]
    store = preload_wells(val_ids, "train")
    eval_ids = [wid for wid in sorted(store) if store[wid].n - store[wid].ps >= 1]
    print(f"val wells={len(eval_ids)}\n")

    # baseline（現行 autoreg_fill, carry_smooth=7 のまま）
    base_pw = evaluate(model, store, stats, cfg, device, amp_dtype, eval_ids,
                       lambda m, w: autoreg_fill(m, w, cfg, stats, device, amp_dtype))
    b_ptw, b_med = ptw(base_pw)
    print(f"{'config':>28} {'pt-weighted':>12} {'median-well':>12}")
    print(f"{'baseline (non-overlap)':>28} {b_ptw:12.2f} {b_med:12.2f}")

    P = cfg.L - cfg.val_known_len
    if args.grid:
        configs = [(P // 2, P // 2), (P // 3, P // 2), (P // 3, P // 3),
                   (P // 4, P // 3), (P // 4, P // 6), (P // 6, P // 6)]
    else:
        configs = [(P // 3, P // 3)]

    best = (None, b_ptw, base_pw)
    for stride, tau in configs:
        pw = evaluate(model, store, stats, cfg, device, amp_dtype, eval_ids,
                      lambda m, w, s=stride, t=tau: overlap_autoreg_fill(
                          m, w, cfg, stats, device, amp_dtype, s, t))
        p, md = ptw(pw)
        mark = ""
        if p < best[1]:
            best = ((stride, tau), p, pw); mark = " *"
        print(f"{'overlap s=%d tau=%d' % (stride, tau):>28} {p:12.2f} {md:12.2f}{mark}")

    print(f"\nbest: {best[0]}  pt-weighted={best[1]:.2f}ft  "
          f"(baseline {b_ptw:.2f}ft, Δ={best[1]-b_ptw:+.2f}ft)")

    # 最良設定の worst 坑井を baseline と並べる
    if best[0] is not None:
        base_map = {x[0]: x[1] for x in base_pw}
        worst = sorted(best[2], key=lambda x: -x[1])[:10]
        print("\nworst wells (overlap vs baseline):")
        for wid, r, npred in worst:
            print(f"  {wid}  overlap={r:7.2f}  baseline={base_map.get(wid, float('nan')):7.2f}  n={npred}")


if __name__ == "__main__":
    main()
