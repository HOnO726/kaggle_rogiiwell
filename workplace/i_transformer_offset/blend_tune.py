"""blend_tune.py — offset ブレンド重みの最適化(val, 再学習なし)

アンサンブルは頭打ち(−0.21ft)なので、支配的レバーの offset ブレンドを詰める。
ens×2(s42+s43)の carry を土台に、距離→重み w(d) の各方式を val で比較して最良を選ぶ。

実行: cd i_transformer_offset && uv run python blend_tune.py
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
VAL_SPLIT = HERE / "val_wells.json"
ENS = ["best_model.pt", "best_model_s43.pt"]   # ens×2(最良)


def cfg_from_ckpt(d):
    return Config(**{k: v for k, v in d.items() if k in {f.name for f in fields(Config)}})


@torch.no_grad()
def carry(model, w, cfg, stats, device, amp):
    true_dip = w.dip.copy(); work = true_dip.copy(); work[w.ps:] = np.nan
    saved = w.dip; w.dip = work
    try:
        autoreg_fill(model, w, cfg, stats, device, amp); seg = w.dip[w.ps:w.n].copy()
    finally:
        w.dip = saved
    return seg


# 重み方式: 距離 d(ft) → offset を混ぜる重み w∈[0,1]
def w_tier_cur(d):  # 現行
    return 0.8 if d < 300 else 0.6 if d < 600 else 0.4 if d < 1000 else 0.2
SCHEMES = {
    "current(0.8/.6/.4/.2)": w_tier_cur,
    "tier(1/.7/.4/.15)": lambda d: 1.0 if d < 300 else 0.7 if d < 600 else 0.4 if d < 1000 else 0.15,
    "tier(1/.8/.5/.2)": lambda d: 1.0 if d < 300 else 0.8 if d < 600 else 0.5 if d < 1000 else 0.2,
    "exp(wmax1,tau500)": lambda d: 1.0 * math.exp(-d / 500),
    "exp(wmax1,tau700)": lambda d: 1.0 * math.exp(-d / 700),
    "exp(wmax.9,tau600)": lambda d: 0.9 * math.exp(-d / 600),
    "exp(wmax1,tau900)": lambda d: 1.0 * math.exp(-d / 900),
}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads(VAL_SPLIT.read_text())
    store = preload_wells(split["val"], "train")
    eval_ids = [w for w in sorted(store) if store[w].n - store[w].ps >= 1]
    pool = preload_wells(split["train"], "train")
    compute_offset_features(store, pool, exclude_self=False)

    # ens×2 carry
    base = {wid: [] for wid in eval_ids}
    for name in ENS:
        ck = torch.load(HERE / name, map_location=device)
        cfg = cfg_from_ckpt(ck["cfg"]); stats = ck["stats"]
        amp = torch.bfloat16 if device.type == "cuda" else None
        m = build_model(cfg, device); m.load_state_dict(ck["model"]); m.eval()
        for wid in eval_ids:
            base[wid].append(carry(m, store[wid], cfg, stats, device, amp))
    carry_pred = {wid: np.mean(np.stack(base[wid]), axis=0) for wid in eval_ids}

    def rmse(scheme):
        se = n = 0.0
        for wid in eval_ids:
            w = store[wid]; ps, nn = w.ps, w.n
            pr = carry_pred[wid].copy()
            if float(w.off_cov) > 0.5:
                off_anch = (w.off_dip - w.off_dip[ps - 1] + w.dip[ps - 1])[ps:nn]
                wt = float(np.clip(scheme(float(w.off_dist)), 0.0, 1.0))
                pr = (1 - wt) * pr + wt * off_anch
            gt = w.dip[ps:nn]; v = ~np.isnan(gt); d = pr[v] - gt[v]
            se += float(np.sum(d * d)); n += int(v.sum())
        return math.sqrt(se / n)

    print(f"ens×2 carry のみ(blend無): {rmse(lambda d: 0.0):.2f}ft\n")
    print(f"{'scheme':>26} {'RMSE':>8}")
    best = (None, 1e9)
    for name, fn in SCHEMES.items():
        r = rmse(fn)
        if r < best[1]:
            best = (name, r)
        print(f"{name:>26} {r:8.2f}")
    print(f"\nbest: {best[0]}  {best[1]:.2f}ft   (現行 tier=13.57, 単体+blend=13.78)")


if __name__ == "__main__":
    main()
