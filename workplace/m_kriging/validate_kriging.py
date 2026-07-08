"""validate_kriging.py — dip 場の空間回帰（クリギング簡易版）の予測力検証

「dip_resid は 773 本の平行坑井で密サンプリングされた 2D 場 dip(u, v) である」
という見方の検証。GPU 不要・学習不要。l_ の学習と並走できる。

手法（point ごとの局所回帰。universal kriging の linear drift 相当）:
  1. 対象坑井の frame（along-lateral u, 側方 v）に近傍 train 坑井を投影
  2. 各近傍坑井 j の dip を u 軸で対象点に補間 → f_j(u_t)。
     アンカー u_a での自値を引いて正規化（絶対レベルのバイアス回避 = offset 転写と同じ）
  3. 対象点 t ごとに、側方距離 dv_j = v_j(u_t) - v_t の指数重み w_j = exp(-|dv|/LV) で
       - wmean: 重み付き平均（0次 = 従来転写の全坑井版）
       - wlin : 重み付き線形回帰 f = b0 + b1·dv → b0（1次 = 側方 dip 勾配を陽に推定）
  4. アンカー整列（+ true_dip[ps-1]）して予測区間の pt-weighted RMSE を測る

比較基準（同じ val 154 坑井・同じアンカー相対評価）:
  - offset 転写 K=3 線形（validate_offset_well）: 15.81ft（カバレッジ 81%）
  - k_ モデル carry: 14.44ft / k_ ens+blend: 13.39ft / モデル tf 天井: 9.64ft

実行: cd m_kriging && uv run python validate_kriging.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
sys.path.insert(0, str(K_DIR))
from dataset import preload_wells  # noqa: E402  (k_ の loader を再利用)

VAL_SPLIT = K_DIR / "val_wells.json"

# ---- パラメータ（グリッドで比較） ----
DMAX = 3000.0        # 候補坑井の最大重心距離[ft]（offset 特徴の 1500 より広く取る）
AZMAX = 30.0         # 方位差上限[deg]
POOL_STRIDE = 3      # 近傍坑井の点間引き（速度用。u 補間には十分密）
RIDGE = 200.0        # wlin の勾配のリッジ（var[ft^2] に加算; 過激な外挿を抑制）
ANCHOR_EXT = 500.0   # アンカー u が坑井範囲外でも許容するはみ出し距離[ft]
LU_DEFAULT = 300.0   # u 方向はみ出し(端部外挿)の減衰スケール[ft]


def well_frame(w):
    az = math.atan2(float(w.Y[-1] - w.Y[0]), float(w.X[-1] - w.X[0]))
    ca, sa = math.cos(az), math.sin(az)
    return az, ca, sa


def candidates(w, pool, pc, paz, pids):
    az, ca, sa = well_frame(w)
    d = np.hypot(pc[:, 0] - float(w.X.mean()), pc[:, 1] - float(w.Y.mean()))
    adiff = np.abs(np.degrees(paz - az)) % 360.0
    adiff = np.minimum(adiff, 360.0 - adiff)
    ok = (d < DMAX) & (adiff < AZMAX)
    idx = np.where(ok)[0]
    return idx[np.argsort(d[idx])], d, ca, sa


def project_candidates(w, pool, pids, idx, ca, sa):
    """近傍坑井を対象 frame に投影し、対象点 u_t 上の (F, DV, DU) 行列を作る。

    F[t, j]  = 坑井 j の dip を u_t で補間し、アンカー u_a の自値で正規化した値。
               u 範囲外は端の値で外挿（np.interp のクランプ）— 減衰は DU 側で扱う。
    DV[t, j] = 坑井 j の側方位置 v_j(u_t) - 対象の v_t
    DU[t, j] = u_t が坑井 j の u 範囲からはみ出した距離（範囲内は 0）
    アンカー u_a は ANCHOR_EXT までのはみ出しを許容（端の値で正規化）。
    """
    ut = w.X * ca + w.Y * sa
    vt = -w.X * sa + w.Y * ca
    ua = float(ut[w.ps - 1])
    T = w.n
    F = np.full((T, len(idx)), np.nan, dtype=np.float64)
    DV = np.zeros((T, len(idx)), dtype=np.float64)
    DU = np.zeros((T, len(idx)), dtype=np.float64)
    keep = []
    for col, j in enumerate(idx):
        po = pool[pids[j]]
        uo = (po.X * ca + po.Y * sa)[::POOL_STRIDE]
        vo = (-po.X * sa + po.Y * ca)[::POOL_STRIDE]
        dp = po.dip[::POOL_STRIDE].astype(np.float64)
        valid = ~np.isnan(dp)
        if valid.sum() < 2:
            continue
        uo, vo, dp = uo[valid], vo[valid], dp[valid]
        order = np.argsort(uo)
        uo, vo, dp = uo[order], vo[order], dp[order]
        if not (uo[0] - ANCHOR_EXT <= ua <= uo[-1] + ANCHOR_EXT):
            continue                       # アンカー u が許容はみ出しも超える → 除外
        f_at_a = float(np.interp(ua, uo, dp))          # 範囲外は端の値
        F[:, col] = np.interp(ut, uo, dp) - f_at_a     # 全点埋め（端はクランプ外挿）
        DU[:, col] = np.maximum(0.0, np.maximum(uo[0] - ut, ut - uo[-1]))
        DV[:, col] = np.interp(ut, uo, vo) - vt
        keep.append(col)
    if not keep:
        return None, None, None
    return F[:, keep], DV[:, keep], DU[:, keep]


def predict(F, DV, DU, lv, estimator, lu=LU_DEFAULT):
    """点ごとの重み付き 0次/1次回帰。返り値 (pred, sw)。

    重み = exp(-|dv|/lv) · exp(-du/lu)。側方距離と端部外挿距離の両方で減衰。
    sw = 重み質量（信頼度。ブレンド側で可変重みに使う）。候補ゼロ点は pred=NaN, sw=0。
    """
    M = ~np.isnan(F)
    Fz = np.nan_to_num(F)
    W = np.exp(-np.abs(DV) / lv) * np.exp(-DU / lu) * M
    sw = W.sum(1)
    covd = sw > 1e-12
    mv = np.where(covd, (W * DV).sum(1) / np.maximum(sw, 1e-12), 0.0)
    mf = np.where(covd, (W * Fz).sum(1) / np.maximum(sw, 1e-12), 0.0)
    if estimator == "wmean":
        return np.where(covd, mf, np.nan), sw
    dvc = DV - mv[:, None]
    var = (W * dvc * dvc).sum(1) / np.maximum(sw, 1e-12)
    cov = (W * dvc * (Fz - mf[:, None])).sum(1) / np.maximum(sw, 1e-12)
    b1 = cov / (var + RIDGE)               # リッジ付き勾配
    b0 = mf - b1 * mv                      # dv=0（対象位置）での値
    return np.where(covd, b0, np.nan), sw


def main():
    split = json.loads(VAL_SPLIT.read_text())
    print("loading wells ...")
    pool = preload_wells(split["train"], "train")
    store = preload_wells(split["val"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    # (estimator, LV[側方減衰], LU[端部外挿減衰])。LU=1e9 は「外挿にペナルティ無し」
    schemes = [("wmean", 200.0, 150.0), ("wmean", 200.0, 300.0),
               ("wmean", 200.0, 600.0), ("wmean", 200.0, 1e9),
               ("wmean", 400.0, 300.0)]
    acc = {s: [] for s in schemes}          # (se, n) covered のみ
    acc_full = {s: [] for s in schemes}     # fallback=アンカー一定 を含む全点
    base_acc = []                           # アンカー一定 baseline
    tier_acc = {s: {} for s in schemes}     # 最近傍距離ティア別
    n_cov_wells = 0

    eval_ids = [wid for wid in sorted(store) if store[wid].n - store[wid].ps >= 1]
    for wid in eval_ids:
        w = store[wid]
        ps, n = w.ps, w.n
        gt = w.dip[ps:n].astype(np.float64)
        valid = ~np.isnan(gt)
        if not valid.any():
            continue
        dip_a = float(w.dip[ps - 1]) if not np.isnan(w.dip[ps - 1]) else 0.0
        bd = dip_a - gt[valid]
        base_acc.append((float(np.sum(bd * bd)), int(valid.sum())))

        idx, d, ca, sa = candidates(w, pool, pc, paz, pids)
        FD = (project_candidates(w, pool, pids, idx, ca, sa)
              if len(idx) else (None, None, None))
        if FD[0] is None:
            for s in schemes:               # カバー無し坑井 → 全点 fallback
                acc_full[s].append((float(np.sum(bd * bd)), int(valid.sum())))
            continue
        n_cov_wells += 1
        F, DV, DU = FD
        d0 = float(d[idx[0]])
        tier = "<300" if d0 < 300 else "<600" if d0 < 600 else "<1000" if d0 < 1000 else ">=1000"

        for s in schemes:
            est, lv, lu = s
            pr_rel, _sw = predict(F, DV, DU, lv, est, lu=lu)   # アンカー相対の場の値
            pr = pr_rel[ps:n] + dip_a                 # アンカー整列
            m = valid & ~np.isnan(pr)
            if m.any():
                dd = pr[m] - gt[m]
                se, k = float(np.sum(dd * dd)), int(m.sum())
                acc[s].append((se, k))
                t = tier_acc[s].setdefault(tier, [0.0, 0])
                t[0] += se; t[1] += k
            # full: 非カバー点は fallback（アンカー一定）
            fb = np.where(np.isnan(pr), dip_a, pr)
            dd = fb[valid] - gt[valid]
            acc_full[s].append((float(np.sum(dd * dd)), int(valid.sum())))

    def rmse(pairs):
        se = sum(p[0] for p in pairs); k = sum(p[1] for p in pairs)
        return math.sqrt(se / k) if k else float("nan"), k

    b, bk = rmse(base_acc)
    print(f"\nval wells={len(eval_ids)}  field-covered={n_cov_wells}")
    print(f"baseline(anchor一定) = {b:.2f}ft  ({bk} pts)")
    print(f"(参考) offset転写K=3: 15.81 / k_ carry: 14.44 / k_ens+blend: 13.39 / tf天井: 9.64\n")
    print(f"{'scheme':>14} | {'covered':>16} | {'full(+fallback)':>16} | tiers(<300/<600/<1000/>=1000)")
    print("-" * 100)
    for s in schemes:
        r_c, k_c = rmse(acc[s])
        r_f, _ = rmse(acc_full[s])
        ts = []
        for t in ("<300", "<600", "<1000", ">=1000"):
            if t in tier_acc[s]:
                se, k = tier_acc[s][t]
                ts.append(f"{math.sqrt(se / k):5.1f}")
            else:
                ts.append("  -  ")
        cov_pct = 100.0 * k_c / bk
        lu_lbl = "inf" if s[2] > 1e8 else f"{s[2]:.0f}"
        print(f"{s[0]:>6} LV={s[1]:4.0f} LU={lu_lbl:>4} | {r_c:7.2f} ({cov_pct:5.1f}%) | "
              f"{r_f:16.2f} | " + " / ".join(ts))


if __name__ == "__main__":
    main()
