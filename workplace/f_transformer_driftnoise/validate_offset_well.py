"""validate_offset_well.py — 近傍 offset well の dip が対象坑井 dip を予測できるか検証

空間チェックで坑井は密に平行配置と判明。各 val 坑井について、近接・平行な train 坑井
(offset well, dip 全区間既知)を探し、その dip_resid を対象坑井の予測区間に転写して
真の dip をどれだけ当てられるか測る。強い予測子なら「新情報」で天井(~17.7ft)を破りうる。

転写(アライン): 対象坑井の平均方位 az に沿う along-lateral 座標
  u = X*cos(az) + Y*sin(az)
で両坑井を並べ、offset の dip を u について線形補間して対象点に載せる(平行well前提)。

評価(予測区間 [ps:n], test 相当):
  A) anchor-rel : offset_dip をアンカー(ps-1)相対化 (定数オフセット除去)
  B) calib      : 既知区間[:ps]で offset→true の (bias) を最小二乗較正してから適用
比較対象: モデル carry ~17.7ft, tf ~11.3ft。

実行: cd f_transformer_driftnoise && uv run python validate_offset_well.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FEAT_ROOT = REPO_ROOT / "data_rogii" / "features"
VAL_SPLIT = Path(__file__).resolve().parent / "val_wells.json"

DMAX = 1500.0     # offset 候補の最大重心距離[ft]
AZMAX = 30.0      # 方位差の上限[deg]
KMAX = 3          # 使う offset well 数(近い順)


def load_all(split):
    wells = {}
    for p in sorted((FEAT_ROOT / split / "horizontal").glob("*__horizontal.csv")):
        wid = p.name.split("__")[0]
        h = pd.read_csv(p, usecols=["X", "Y", "dip_resid", "ps_idx"])
        x = h["X"].to_numpy(float); y = h["Y"].to_numpy(float)
        az = math.atan2(y[-1] - y[0], x[-1] - x[0])
        wells[wid] = dict(x=x, y=y, dip=h["dip_resid"].to_numpy(float),
                          ps=int(h["ps_idx"].iloc[0]),
                          xc=float(x.mean()), yc=float(y.mean()), az=az)
    return wells


def azdiff(a, b):
    d = abs(math.degrees(a - b)) % 360
    return min(d, 360 - d)


def transfer(tgt, off):
    """offset dip を対象点の along-lateral 座標に線形補間で載せる。"""
    ca, sa = math.cos(tgt["az"]), math.sin(tgt["az"])
    ut = tgt["x"] * ca + tgt["y"] * sa
    uo = off["x"] * ca + off["y"] * sa
    order = np.argsort(uo)
    return np.interp(ut, uo[order], off["dip"][order])


def evaluate(est, true_dip, ps, n, mode="anchor"):
    a = ps - 1
    if mode == "calib":
        # 既知区間 [max(0,a-512), a] で bias を最小二乗(スケール1固定, オフセットのみ)
        lo = max(0, a - 512)
        k = slice(lo, a + 1)
        m = ~(np.isnan(est[k]) | np.isnan(true_dip[k]))
        bias = float(np.mean(true_dip[k][m] - est[k][m])) if m.any() else 0.0
        pr = est[ps:n] + bias
    else:  # anchor
        pr = est[ps:n] - est[a] + true_dip[a]
    gt = true_dip[ps:n]
    valid = ~(np.isnan(pr) | np.isnan(gt))
    if valid.sum() < 5:
        return None
    d = pr[valid] - gt[valid]
    return math.sqrt(float(np.mean(d * d))), int(valid.sum())


def main():
    print("loading wells ...")
    train = load_all("train")
    val_ids = json.loads(VAL_SPLIT.read_text())["val"]
    tr_ids = [w for w in train if w not in set(val_ids)]  # offset は非val(=真のtrain)から
    trc = np.array([(train[w]["xc"], train[w]["yc"]) for w in tr_ids])

    rows_a, rows_c = [], []
    n_cov = 0
    for vid in val_ids:
        if vid not in train:
            continue
        t = train[vid]
        ps, n = t["ps"], len(t["dip"])
        if n - ps < 10:
            continue
        d = np.hypot(trc[:, 0] - t["xc"], trc[:, 1] - t["yc"])
        cand = [(d[i], tr_ids[i]) for i in np.argsort(d)
                if d[i] < DMAX and azdiff(t["az"], train[tr_ids[i]]["az"]) < AZMAX]
        cand = cand[:KMAX]
        if not cand:
            continue
        n_cov += 1
        # 複数 offset の転写 dip を平均
        ests = [transfer(t, train[wid]) for _, wid in cand]
        est = np.nanmean(np.stack(ests), axis=0)
        ra = evaluate(est, t["dip"], ps, n, "anchor")
        rc = evaluate(est, t["dip"], ps, n, "calib")
        if ra:
            rows_a.append((vid, ra[0], ra[1], len(cand), cand[0][0]))
        if rc:
            rows_c.append((vid, rc[0], rc[1]))

    def ptw(rows):
        r = np.array([x[1] for x in rows]); wn = np.array([x[2] for x in rows], float)
        return math.sqrt(float(np.sum(wn * r * r) / np.sum(wn))), float(np.median(r))

    print(f"\nval={len(val_ids)}  offset候補あり(cov)={n_cov}  "
          f"(距離<{DMAX:.0f}ft & 方位差<{AZMAX:.0f}°)")
    pa, ma = ptw(rows_a); pc, mc = ptw(rows_c)
    print(f"\n{'method':>24} {'pt-weighted':>12} {'median-well':>12}")
    print(f"{'offset (anchor-rel)':>24} {pa:12.2f} {ma:12.2f}")
    print(f"{'offset (calib on known)':>24} {pc:12.2f} {mc:12.2f}")
    print(f"{'(参考) model carry':>24} {17.72:12.2f} {'':>12}")
    print(f"{'(参考) model tf':>24} {11.30:12.2f} {'':>12}")

    # 近い offset があるほど当たるか (距離別)
    ra = np.array([x[1] for x in rows_a]); dist = np.array([x[4] for x in rows_a])
    print("\noffset 距離別 anchor-rel RMSE:")
    for lo, hi in [(0, 300), (300, 600), (600, 1000), (1000, 1500)]:
        m = (dist >= lo) & (dist < hi)
        if m.any():
            print(f"  {lo:4d}-{hi:4d}ft (n={m.sum():3d}): "
                  f"RMSE={math.sqrt(np.mean(ra[m]**2)):.1f}  median={np.median(ra[m]):.1f}")


if __name__ == "__main__":
    main()
