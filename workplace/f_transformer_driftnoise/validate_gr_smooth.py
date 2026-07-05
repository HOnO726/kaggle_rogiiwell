"""validate_gr_smooth.py — horizontal/typewell GR 平滑化が GR マッチングを改善するか検証

仮説: horizontal GR は typewell より高解像度。両者を（解像度を揃えて）平滑化すると、
GR signature の対応づけ（最近傍マッチ）が安定し、dip 推定の相関が上がるのでは。

各平滑設定 (Wh, Wt) について、gr_norm を平滑 → 各 horizontal 点で GR 最近傍 typewell を
探し matchTVT を得る → dip_match = matchTVT - baseline → rolling median(101) →
アンカー相対で真の dip_resid と比較（相関 r と RMSE）。

相関 r は offset 不変で「GR で dip をどれだけ読めるか」の指標。これが上がれば
cross-attention も恩恵を受けうる（＝再学習の価値あり）。

実行:
  cd f_transformer_driftnoise && uv run python validate_gr_smooth.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FEAT_ROOT = REPO_ROOT / "data_rogii" / "features"

# 急傾斜(相関が問題になる)＋普通の坑井を混ぜる
WELLS = ["708caea9", "6767c111", "807f0298", "059c8f24", "028d7b28",  # steep
         "fb03ae90", "d7eb0be8", "727a3a10",                          # 反転/平坦
         "02e7fe5a", "10a1281a", "000d7d20", "09ec2ca9"]              # 普通

# (Wh, Wt): horizontal 窓, typewell 窓。1=平滑なし(現状の nn1 相当は Wh=Wt=1)
CONFIGS = [(1, 1), (11, 11), (31, 11), (31, 31), (51, 21), (71, 31), (101, 41)]


def smooth(x, w):
    if w <= 1:
        return x
    return pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()


def load(wid):
    h = pd.read_csv(FEAT_ROOT / "train" / "horizontal" / f"{wid}__horizontal.csv",
                    usecols=["gr_norm", "baseline_TVT", "dip_resid", "ps_idx"])
    tw = pd.read_csv(FEAT_ROOT / "train" / "typewell" / f"{wid}__typewell.csv",
                     usecols=["gr_norm", "TVT"])
    return h, tw


def nearest_match_tvt(gh, gt, tvt):
    """各 horizontal GR に最も近い typewell の TVT。O(H*T) をチャンクで。"""
    H = len(gh)
    out = np.empty(H, dtype=np.float64)
    step = 2048
    for i in range(0, H, step):
        d = np.abs(gh[i:i + step, None] - gt[None, :])   # (chunk, T)
        out[i:i + step] = tvt[np.argmin(d, axis=1)]
    return out


def anchor_rel_stats(dip_est, dip_true, ps, n):
    a = ps - 1
    lo = max(0, a - 20)
    ea = np.nanmedian(dip_est[lo:a + 1]); ta = dip_true[a]
    er = dip_est[ps:n] - ea; tr = dip_true[ps:n] - ta
    m = ~(np.isnan(er) | np.isnan(tr))
    if m.sum() < 5:
        return float("nan"), float("nan"), 0
    rmse = float(np.sqrt(np.mean((er[m] - tr[m]) ** 2)))
    r = float(np.corrcoef(er[m], tr[m])[0, 1])
    return rmse, r, int(m.sum())


def main():
    rows = {c: [] for c in CONFIGS}
    for wid in WELLS:
        h, tw = load(wid)
        gr_h = h["gr_norm"].to_numpy(float); base = h["baseline_TVT"].to_numpy(float)
        dip_true = h["dip_resid"].to_numpy(float); ps = int(h["ps_idx"].iloc[0]); n = len(gr_h)
        gr_tw = tw["gr_norm"].to_numpy(float); tvt = tw["TVT"].to_numpy(float)
        for (Wh, Wt) in CONFIGS:
            gh = smooth(gr_h, Wh); gt = smooth(gr_tw, Wt)
            mt = nearest_match_tvt(gh, gt, tvt)
            dip_est = mt - base
            dip_med = pd.Series(dip_est).rolling(101, center=True, min_periods=5).median().to_numpy()
            rmse, r, npt = anchor_rel_stats(dip_med, dip_true, ps, n)
            rows[(Wh, Wt)].append((wid, rmse, r, npt))

    print(f"{'(Wh,Wt)':>10} {'ptw-RMSE':>9} {'mean-r':>7} {'median-r':>9}")
    for c in CONFIGS:
        rr = rows[c]
        rmses = np.array([x[1] for x in rr]); rs = np.array([x[2] for x in rr])
        wn = np.array([x[3] for x in rr], float)
        ok = ~np.isnan(rmses)
        ptw = np.sqrt(np.sum(wn[ok] * rmses[ok] ** 2) / np.sum(wn[ok]))
        print(f"{str(c):>10} {ptw:9.1f} {np.nanmean(rs):7.2f} {np.nanmedian(rs):9.2f}")

    # 相関ベースで最良設定の per-well r（現状 (1,1) と比較）
    print("\nper-well 相関 r  [(1,1) → best]:")
    base_r = {x[0]: x[2] for x in rows[(1, 1)]}
    # 平均 r が最大の設定
    best_c = max(CONFIGS, key=lambda c: np.nanmean([x[2] for x in rows[c]]))
    best_r = {x[0]: x[2] for x in rows[best_c]}
    print(f"  best config = {best_c}")
    for wid in WELLS:
        print(f"  {wid}  {base_r[wid]:+.2f} -> {best_r[wid]:+.2f}")


if __name__ == "__main__":
    main()
