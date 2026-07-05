"""blend_offset.py — k_ (offset attention)モデルの carry に offset転写をさらにブレンド

i_ の blend_offset.py と同一プロトコル。k_ は offset を memory として学習済みだが、
出力側の距離ティア・ブレンドがさらに上乗せになるか（それとも学習が既に取り切って
いて上乗せゼロか）を確認する。

  blended = (1-w)*model_carry + w*off_anchored     (off_anchored は w.off_dip をアンカー整列)
  w は offset 距離のティア。offset 無し(off_cov=0)は model のみ。

比較対象: i_ 単体 15.22 / i_+tier 13.78 / i_ アンサンブル×2+tier(1/.7/.4/.15) 13.54。

実行: cd k_offset_attention && uv run python blend_offset.py
"""
from __future__ import annotations

import json
import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from dataset import preload_wells, compute_offset_features
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "best_model.pt"
VAL_SPLIT = HERE / "val_wells.json"


def cfg_from_ckpt(d):
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


@torch.no_grad()
def model_carry(model, w, cfg, stats, device, amp):
    true_dip = w.dip.copy()
    work = true_dip.copy(); work[w.ps:] = np.nan
    saved = w.dip; w.dip = work
    try:
        autoreg_fill(model, w, cfg, stats, device, amp)
        md = w.dip.copy()
    finally:
        w.dip = saved
    return md, true_dip


def w_tier(d):
    return 0.8 if d < 300 else 0.6 if d < 600 else 0.4 if d < 1000 else 0.2


def w_tier_tuned(d):
    # i_ の blend_tune.py で最適化された重み（最終提出構成）
    return 1.0 if d < 300 else 0.7 if d < 600 else 0.4 if d < 1000 else 0.15


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = cfg_from_ckpt(ckpt["cfg"]); stats = ckpt["stats"]
    amp = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    model = build_model(cfg, device); model.load_state_dict(ckpt["model"]); model.eval()

    split = json.loads(VAL_SPLIT.read_text())
    store = preload_wells(split["val"], "train")
    eval_ids = [w for w in sorted(store) if store[w].n - store[w].ps >= 1]
    pool = preload_wells(split["train"], "train")
    cov = compute_offset_features(store, pool, exclude_self=False)
    print(f"val={len(eval_ids)}  offset cov={cov}\n")

    schemes = {"model_only": None, "w=0.3": 0.3, "w=0.5": 0.5,
               "tier": "tier", "tier_tuned": "tier_tuned"}
    acc = {k: [] for k in schemes}
    for vid in eval_ids:
        w = store[vid]; ps, n = w.ps, w.n
        md, true_dip = model_carry(model, w, cfg, stats, device, amp)
        has_off = float(w.off_cov) > 0.5
        if has_off:
            off_anch = w.off_dip - w.off_dip[ps - 1] + true_dip[ps - 1]
            d0 = float(w.off_dist)
        gt = true_dip[ps:n]; valid = ~np.isnan(gt)
        for name, sch in schemes.items():
            if sch is None or not has_off:
                pr = md[ps:n]
            else:
                wt = (w_tier(d0) if sch == "tier"
                      else w_tier_tuned(d0) if sch == "tier_tuned" else sch)
                pr = (1 - wt) * md[ps:n] + wt * off_anch[ps:n]
            dd = pr[valid] - gt[valid]
            acc[name].append((float(np.sum(dd * dd)), int(valid.sum())))

    print(f"{'scheme':>12} {'pt-weighted RMSE':>18}")
    base = None
    for name in schemes:
        se = sum(x[0] for x in acc[name]); nn = sum(x[1] for x in acc[name])
        r = math.sqrt(se / nn)
        if name == "model_only":
            base = r
        mark = f"  (Δ{r-base:+.2f})" if name != "model_only" else ""
        print(f"{name:>12} {r:18.2f}{mark}")
    print(f"\n(参考) i_ 単体=15.22, i_+tier=13.78, i_ ens2+tier_tuned=13.54")


if __name__ == "__main__":
    main()
