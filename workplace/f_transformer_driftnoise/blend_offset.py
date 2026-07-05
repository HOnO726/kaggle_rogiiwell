"""blend_offset.py — f_ carry と近傍 offset well 転写のブレンド(推論のみ, 再学習なし)

offset 転写(anchor相対)は単独で carry(17.72)を上回る(15.81)。ここではモデル carry と
offset 転写を offset 距離で重み付けブレンドし、val 全体で無料改善を確認する。

  blended(t) = (1-w)*model_carry(t) + w*offset_anchored(t)      t∈[ps,n]
  offset_anchored(t) = offset_transfer(t) - offset_transfer(ps-1) + dip_known(ps-1)
  w は offset 距離で決める(近いほど offset を信頼)。offset 無しの坑井は model のみ。

offset プールは非 val の train のみ(val→val リーク回避=保守的; 実 test は 773 全部使用可)。

実行: cd f_transformer_driftnoise && uv run python blend_offset.py
"""
from __future__ import annotations

import json
import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import preload_wells
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "best_model.pt"
VAL_SPLIT = Path(__file__).resolve().parent / "val_wells.json"
FEAT_ROOT = Path(__file__).resolve().parents[2] / "data_rogii" / "features"

DMAX, AZMAX, KMAX = 1500.0, 30.0, 3


def cfg_from_ckpt(d):
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


def load_offpool(exclude):
    pool = {}
    for p in sorted((FEAT_ROOT / "train" / "horizontal").glob("*__horizontal.csv")):
        wid = p.name.split("__")[0]
        if wid in exclude:
            continue
        h = pd.read_csv(p, usecols=["X", "Y", "dip_resid"])
        x = h["X"].to_numpy(float); y = h["Y"].to_numpy(float)
        pool[wid] = dict(x=x, y=y, dip=h["dip_resid"].to_numpy(float),
                         az=math.atan2(y[-1] - y[0], x[-1] - x[0]),
                         xc=float(x.mean()), yc=float(y.mean()))
    return pool


def azdiff(a, b):
    d = abs(math.degrees(a - b)) % 360
    return min(d, 360 - d)


def transfer(tx, ty, az, off):
    ca, sa = math.cos(az), math.sin(az)
    ut = tx * ca + ty * sa
    uo = off["x"] * ca + off["y"] * sa
    order = np.argsort(uo)
    return np.interp(ut, uo[order], off["dip"][order])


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = cfg_from_ckpt(ckpt["cfg"]); stats = ckpt["stats"]
    amp = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    model = build_model(cfg, device); model.load_state_dict(ckpt["model"]); model.eval()

    val_ids = json.loads(VAL_SPLIT.read_text())["val"]
    store = preload_wells(val_ids, "train")
    eval_ids = [w for w in sorted(store) if store[w].n - store[w].ps >= 1]
    print("loading offset pool (non-val train) ...")
    pool = load_offpool(set(val_ids))
    poolids = list(pool); pc = np.array([(pool[w]["xc"], pool[w]["yc"]) for w in poolids])
    print(f"val={len(eval_ids)}  offpool={len(poolids)}\n")

    schemes = {"model_only": None, "w=0.3": 0.3, "w=0.5": 0.5, "w=0.7": 0.7, "tier": "tier"}
    acc = {k: [] for k in schemes}
    n_cov = 0
    for vid in eval_ids:
        w = store[vid]; ps, n = w.ps, w.n
        md, true_dip = model_carry(model, w, cfg, stats, device, amp)
        az = math.atan2(w.Y[-1] - w.Y[0], w.X[-1] - w.X[0])
        d = np.hypot(pc[:, 0] - w.X.mean(), pc[:, 1] - w.Y.mean())
        cand = [(d[i], poolids[i]) for i in np.argsort(d)
                if d[i] < DMAX and azdiff(az, pool[poolids[i]]["az"]) < AZMAX][:KMAX]
        if cand:
            n_cov += 1
            ests = [transfer(w.X, w.Y, az, pool[wid]) for _, wid in cand]
            offt = np.nanmean(np.stack(ests), axis=0)
            off_anch = offt - offt[ps - 1] + true_dip[ps - 1]
            d0 = cand[0][0]
        else:
            off_anch = None
        gt = true_dip[ps:n]; valid = ~np.isnan(gt)
        for name, sch in schemes.items():
            if sch is None or off_anch is None:
                pr = md[ps:n]
            else:
                wt = w_tier(d0) if sch == "tier" else sch
                pr = (1 - wt) * md[ps:n] + wt * off_anch[ps:n]
            dd = pr[valid] - gt[valid]
            acc[name].append((float(np.sum(dd * dd)), int(valid.sum())))

    print(f"offset カバレッジ = {n_cov}/{len(eval_ids)} ({n_cov/len(eval_ids)*100:.0f}%)\n")
    print(f"{'scheme':>12} {'pt-weighted RMSE':>18}")
    base = None
    for name in schemes:
        se = sum(x[0] for x in acc[name]); nn = sum(x[1] for x in acc[name])
        r = math.sqrt(se / nn)
        if name == "model_only":
            base = r
        mark = f"  (Δ{r-base:+.2f})" if base is not None and name != "model_only" else ""
        print(f"{name:>12} {r:18.2f}{mark}")


if __name__ == "__main__":
    main()
