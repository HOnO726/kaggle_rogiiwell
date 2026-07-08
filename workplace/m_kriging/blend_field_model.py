"""blend_field_model.py — dip 場（kriging wmean）× モデル carry の点ごとブレンド評価 v2

v1（固定重み w=0.7 → 12.04ft）からの改良:
  1. field 側のカバレッジ拡張: u 範囲外も端の値で外挿し、はみ出し距離 du に
     exp(-du/LU) の減衰（validate_kriging.py の新 predict）
  2. 信頼度可変ブレンド: w(t) = wmax · sw(t) / (sw(t) + s0)
     sw = 点ごとの重み質量（側方距離・坑井数・外挿距離を自動反映）

実行: cd m_kriging && uv run python blend_field_model.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
I_DIR = HERE.parent / "i_transformer_offset"
L_DIR = HERE.parent / "l_transformer_onewindow"
sys.path.insert(0, str(K_DIR))
sys.path.insert(0, str(HERE))
from dataset import preload_wells  # noqa: E402
from validate_kriging import candidates, project_candidates, predict  # noqa: E402

LV = 200.0
LU = 300.0
EST = "wmean"


def main():
    split = json.loads((K_DIR / "val_wells.json").read_text())
    zk = np.load(K_DIR / "carry_dump.npz")
    zi = np.load(I_DIR / "carry_dump.npz")
    zi43 = np.load(I_DIR / "carry_dump_s43.npz")
    zl = np.load(L_DIR / "carry_dump.npz")
    wids = sorted({k.rsplit("_", 1)[0] for k in zk.files})

    print("loading wells for field prediction ...")
    pool = preload_wells(split["train"], "train")
    store = preload_wells(split["val"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    # ---- 各坑井の field 予測（アンカー整列済み）と信頼度 sw を計算 ----
    field, conf = {}, {}
    for wid in wids:
        w = store[wid]
        ps = w.ps
        dip_a = float(w.dip[ps - 1]) if not np.isnan(w.dip[ps - 1]) else 0.0
        idx, d, ca, sa = candidates(w, pool, pc, paz, pids)
        F, DV, DU = (project_candidates(w, pool, pids, idx, ca, sa)
                     if len(idx) else (None, None, None))
        if F is None:
            field[wid] = np.full(w.n, np.nan)
            conf[wid] = np.zeros(w.n)
        else:
            pr, sw = predict(F, DV, DU, LV, EST, lu=LU)
            field[wid] = pr + dip_a
            conf[wid] = sw
    pts_cov = sum(int((~np.isnan(field[w][int(zk[f'{w}_meta'][0]):])).sum()) for w in wids)
    pts_all = sum(int(len(field[w]) - int(zk[f'{w}_meta'][0])) for w in wids)
    print(f"field coverage: {100.0*pts_cov/pts_all:.1f}% of prediction points")

    models = {
        "k+i+i43": lambda wid: (zk[f"{wid}_pred"] + zi[f"{wid}_pred"]
                                + zi43[f"{wid}_pred"]) / 3.0,
        "k+l+i+i43": lambda wid: (zk[f"{wid}_pred"] + zl[f"{wid}_pred"]
                                  + zi[f"{wid}_pred"] + zi43[f"{wid}_pred"]) / 4.0,
    }

    def evaluate(fn):
        se = n = 0.0
        for wid in wids:
            true = zk[f"{wid}_true"]
            ps = int(zk[f"{wid}_meta"][0])
            gt = true[ps:]
            valid = ~np.isnan(gt)
            if not valid.any():
                continue
            d = fn(wid)[ps:][valid] - gt[valid]
            se += float(np.sum(d * d)); n += int(valid.sum())
        return math.sqrt(se / n)

    def fixed_blend(mfn, wgt):
        def fn(wid):
            pr = mfn(wid).astype(np.float64).copy()
            f = field[wid]
            m = ~np.isnan(f)
            pr[m] = (1 - wgt) * pr[m] + wgt * f[m]
            return pr
        return fn

    def conf_blend(mfn, wmax, s0):
        def fn(wid):
            pr = mfn(wid).astype(np.float64).copy()
            f = field[wid]
            m = ~np.isnan(f)
            wt = wmax * conf[wid][m] / (conf[wid][m] + s0)
            pr[m] = (1 - wt) * pr[m] + wt * f[m]
            return pr
        return fn

    print("\n--- 固定重み（v1 と同形, カバレッジ拡張後） ---")
    W_GRID = [0.0, 0.5, 0.7, 0.8, 0.9]
    print(f"{'base':>10} | " + " ".join(f"w={w:>4}" for w in W_GRID))
    for mname, mfn in models.items():
        row = [evaluate(fixed_blend(mfn, w)) for w in W_GRID]
        print(f"{mname:>10} | " + " ".join(f"{r:6.2f}" for r in row))

    print("\n--- 信頼度可変 w(t) = wmax·sw/(sw+s0) ---")
    WMAX = [0.7, 0.8, 0.9, 1.0]
    S0 = [0.2, 0.5, 1.0, 2.0]
    for mname, mfn in models.items():
        print(f"[{mname}]  行=wmax, 列=s0 {S0}")
        for wmax in WMAX:
            row = [evaluate(conf_blend(mfn, wmax, s0)) for s0 in S0]
            print(f"  wmax={wmax:.1f} | " + " ".join(f"{r:6.2f}" for r in row))
    print("\n(参考) v1 ベスト: k+i+i43 + 固定w0.7 = 12.04 / 現行提出 13.39")


if __name__ == "__main__":
    main()
