"""spatial_check.py — 近傍 offset well の実現性を判定する空間分布チェック

確認点:
  1) 座標系: X,Y は全坑井共通のグローバル系か? (各坑井ローカルなら近傍特徴は不可能)
     → 坑井重心の散らばり vs 1坑井の広がり(extent) を比較。
  2) 最近傍距離の分布 (重心間)。1 lateral 長程度に隣接坑井があるか。
  3) test 坑井の最近傍 train 坑井距離 (test の dip を train の既知 dip で補える可能性)。
  4) azimuth 類似 (平行掘削の隣接坑井は dip 挙動が似る)。

実行: cd f_transformer_driftnoise && uv run python spatial_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FEAT_ROOT = REPO_ROOT / "data_rogii" / "features"


def collect(split):
    d = FEAT_ROOT / split / "horizontal"
    rows = []
    for p in sorted(d.glob("*__horizontal.csv")):
        wid = p.name.split("__")[0]
        h = pd.read_csv(p, usecols=["X", "Y"])
        x = h["X"].to_numpy(float); y = h["Y"].to_numpy(float)
        xc, yc = float(np.mean(x)), float(np.mean(y))
        # lateral 広がり(バウンディングボックス対角)
        ext = float(np.hypot(x.max() - x.min(), y.max() - y.min()))
        # heel→toe 方位
        az = float(np.degrees(np.arctan2(y[-1] - y[0], x[-1] - x[0])))
        rows.append((wid, split, xc, yc, ext, az))
    return rows


def nn_dist(pts, other=None):
    """pts の各点について other(既定 pts 自身) への最近傍距離。自己は除外。"""
    if other is None:
        other = pts
        self_mode = True
    else:
        self_mode = False
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        d = np.hypot(other[:, 0] - p[0], other[:, 1] - p[1])
        if self_mode:
            d[i] = np.inf
        out[i] = d.min()
    return out


def main():
    tr = collect("train")
    te = collect("test")
    print(f"train wells={len(tr)}  test wells={len(te)}")
    df = pd.DataFrame(tr + te, columns=["wid", "split", "xc", "yc", "ext", "az"])

    # --- 1) 座標系: グローバル vs ローカル ---
    spread = np.hypot(df["xc"].std(), df["yc"].std())
    ext_med = df["ext"].median()
    print("\n[1] 座標系チェック")
    print(f"  重心の散らばり(std of xc,yc)     : {spread:12.1f}")
    print(f"  1坑井の広がり extent 中央値       : {ext_med:12.1f}")
    print(f"  X 範囲: [{df.xc.min():.0f}, {df.xc.max():.0f}]  幅={df.xc.max()-df.xc.min():.0f}")
    print(f"  Y 範囲: [{df.yc.min():.0f}, {df.yc.max():.0f}]  幅={df.yc.max()-df.yc.min():.0f}")
    ratio = spread / max(ext_med, 1e-9)
    if ratio < 2:
        print(f"  → 散らばり/広がり={ratio:.2f} < 2: 各坑井ローカル座標の疑い濃厚 (近傍特徴は不可)")
    else:
        print(f"  → 散らばり/広がり={ratio:.2f}: グローバル座標らしい (近傍が定義できる)")

    # --- 2) 最近傍距離(全坑井, 重心間) ---
    allpts = df[["xc", "yc"]].to_numpy()
    nnd = nn_dist(allpts)
    print("\n[2] 最近傍距離(全坑井 重心間) の分布")
    for q in (10, 25, 50, 75, 90):
        print(f"  p{q:<2} = {np.percentile(nnd, q):12.1f}")
    print(f"  (参考) extent 中央値 = {ext_med:.1f}  → 最近傍/extent 中央比 = {np.median(nnd)/ext_med:.2f}")

    # --- 3) test → 最近傍 train 距離 ---
    trpts = df[df.split == "train"][["xc", "yc"]].to_numpy()
    tepts = df[df.split == "test"][["xc", "yc"]].to_numpy()
    t2t = nn_dist(tepts, trpts)
    print("\n[3] test → 最近傍 train 距離")
    for q in (10, 25, 50, 75, 90):
        print(f"  p{q:<2} = {np.percentile(t2t, q):12.1f}")
    frac_close = float(np.mean(t2t < ext_med))
    print(f"  extent 中央値内に train がある test の割合 = {frac_close*100:.1f}%")

    # --- 4) 近傍坑井の azimuth 類似(全坑井の最近傍ペアで方位差) ---
    az = df["az"].to_numpy()
    azdiff = []
    for i, p in enumerate(allpts):
        d = np.hypot(allpts[:, 0] - p[0], allpts[:, 1] - p[1]); d[i] = np.inf
        j = int(np.argmin(d))
        dd = abs(az[i] - az[j]) % 360
        azdiff.append(min(dd, 360 - dd))
    azdiff = np.array(azdiff)
    print("\n[4] 最近傍ペアの掘削方位差(deg)")
    print(f"  中央値 = {np.median(azdiff):.1f}  (小さいほど平行=dip挙動が似る)")
    print(f"  方位差<30° の割合 = {np.mean(azdiff < 30)*100:.1f}%")


if __name__ == "__main__":
    main()
