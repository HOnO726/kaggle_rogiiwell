"""variogram.py — dip 場の異方性バリオグラム推定（ordinary kriging 本式化の①）

ROADMAP レバー4。m_kriging の指数重み平均（LV=200 は手で置いた値）を、
データから推定した共分散構造に置き換えるための前段。

推定対象（アンカー相対 dip 場の半バリオグラム）:
  γ(Δv, u_rel) = 0.5 · E[(D_i(u) - D_j(u))²]
    D_x(u)  = 坑井 x の dip をアンカー u_a で正規化した値（= 予測時と同じ量）
    Δv      = 2 坑井の側方距離、u_rel = |u - u_a|（アンカーからの along-lateral 距離）

ペアの取り方（pool = train 619 坑井のみ。val は使わない）:
  各 pool 坑井 i をターゲットに見立て、近傍候補 j を i の frame に投影
  （validate_kriging.project_candidates を再利用 = 予測時と完全に同じ前処理）。
  (a) ターゲット i ↔ 近傍 j、(b) 近傍 j ↔ 近傍 k の両方を採取。
  外挿サンプル（du > 0）はバリオグラムからは除外。

モデル fit（分離型）:
  γ(Δv, u_rel) = s²(u_rel) · [n0 + (1 - n0)(1 - exp(-Δv / lv))]
  s²(u_rel) は u_rel ビンごとの自由スケール（予測時は線形補間）。
  (n0, lv) はグリッド探索、s² は各ビンの重み付き最小二乗解。

出力: o_gp/variogram.json {n0, lv, u_centers, s2}

実行: cd o_gp && uv run python variogram.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
M_DIR = HERE.parent / "m_kriging"
sys.path.insert(0, str(K_DIR))
sys.path.insert(0, str(M_DIR))
from dataset import preload_wells                                  # noqa: E402
from validate_kriging import candidates, project_candidates       # noqa: E402
import validate_kriging as vk                                      # noqa: E402

STRIDE_T = 8          # ペア採取の点間引き（バリオグラムには十分密）
DV_EDGES = np.array([0, 50, 100, 200, 300, 500, 800, 1200, 2000, 3000], dtype=float)
U_EDGES = np.array([0, 500, 1000, 2000, 4000, 8000, 100000], dtype=float)
N0_GRID = np.linspace(0.02, 0.6, 30)
LV_GRID = np.array([50, 75, 100, 150, 200, 300, 400, 600, 800, 1200,
                    1600, 2200, 3000], dtype=float)
MIN_BIN_PAIRS = 1000   # これ未満の u ビンは保存から除外（疎で信頼できない）


def collect(pool, pids, pc, paz):
    """(u_bin, dv_bin) ごとの [Σr², ペア数] を貯める。"""
    nu, nv = len(U_EDGES) - 1, len(DV_EDGES) - 1
    se = np.zeros((nu, nv))
    ct = np.zeros((nu, nv), dtype=np.int64)
    for wi, wid in enumerate(pids):
        w = pool[wid]
        ps, n = w.ps, w.n
        if n - ps < STRIDE_T:
            continue
        idx, _d, ca, sa = candidates(w, pool, pc, paz, pids)
        idx = np.array([j for j in idx if pids[j] != wid])   # 自分自身を除外
        if len(idx) == 0:
            continue
        F, DV, DU = project_candidates(w, pool, pids, idx, ca, sa)
        if F is None:
            continue
        ut = w.X * ca + w.Y * sa
        ua = float(ut[ps - 1])
        t_idx = np.arange(ps, n, STRIDE_T)
        dip_a = float(w.dip[ps - 1]) if not np.isnan(w.dip[ps - 1]) else np.nan
        D_i = w.dip[t_idx].astype(np.float64) - dip_a        # ターゲットのアンカー相対 dip
        u_rel = np.abs(ut[t_idx] - ua)
        Ft, DVt, DUt = F[t_idx], DV[t_idx], DU[t_idx]
        ok_col = DUt <= 0.0                                   # 外挿サンプルは除外
        ub = np.clip(np.searchsorted(U_EDGES, u_rel, side="right") - 1, 0, nu - 1)

        # (a) ターゲット ↔ 近傍
        va = ~np.isnan(D_i)[:, None] & ok_col
        if va.any():
            r = Ft - D_i[:, None]
            sep = np.abs(DVt)
            vb = np.clip(np.searchsorted(DV_EDGES, sep, side="right") - 1, 0, nv - 1)
            for t in range(len(t_idx)):
                cols = np.where(va[t])[0]
                if len(cols):
                    np.add.at(se[ub[t]], vb[t, cols], 0.5 * r[t, cols] ** 2)
                    np.add.at(ct[ub[t]], vb[t, cols], 1)

        # (b) 近傍 ↔ 近傍（ペア数を稼ぐ・大 Δv を埋める）
        m = Ft.shape[1]
        if m >= 2:
            ju, ku = np.triu_indices(m, k=1)
            r2 = 0.5 * (Ft[:, ju] - Ft[:, ku]) ** 2
            sep = np.abs(DVt[:, ju] - DVt[:, ku])
            pv = ok_col[:, ju] & ok_col[:, ku]
            vb = np.clip(np.searchsorted(DV_EDGES, sep, side="right") - 1, 0, nv - 1)
            for t in range(len(t_idx)):
                cols = np.where(pv[t])[0]
                if len(cols):
                    np.add.at(se[ub[t]], vb[t, cols], r2[t, cols])
                    np.add.at(ct[ub[t]], vb[t, cols], 1)
        if (wi + 1) % 100 == 0:
            print(f"  {wi + 1}/{len(pids)} wells")
    return se, ct


def fit(gamma, ct):
    """分離型モデルのグリッド探索 fit。返り値 (n0, lv, s2[u_bin])。"""
    dv_c = 0.5 * (DV_EDGES[:-1] + DV_EDGES[1:])
    best = None
    for n0 in N0_GRID:
        for lv in LV_GRID:
            shape = n0 + (1.0 - n0) * (1.0 - np.exp(-dv_c / lv))   # (nv,)
            sse_tot, s2s = 0.0, []
            for u in range(gamma.shape[0]):
                wgt = np.where(ct[u] > 0, ct[u].astype(np.float64), 0.0)
                g = np.nan_to_num(gamma[u])
                num = float(np.sum(wgt * g * shape))
                den = float(np.sum(wgt * shape * shape))
                s2 = max(num / den, 1e-6) if den > 0 else 0.0
                s2s.append(s2)
                resid = g - s2 * shape
                sse_tot += float(np.sum(wgt * resid * resid))
            if best is None or sse_tot < best[0]:
                best = (sse_tot, float(n0), float(lv), s2s)
    return best[1], best[2], best[3]


def main():
    split = json.loads((K_DIR / "val_wells.json").read_text())
    print("loading pool wells ...")
    pool = preload_wells(split["train"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])
    print("collecting pairs ...")
    se, ct = collect(pool, pids, pc, paz)
    gamma = np.where(ct > 0, se / np.maximum(ct, 1), np.nan)

    dv_c = 0.5 * (DV_EDGES[:-1] + DV_EDGES[1:])
    u_c = 0.5 * (U_EDGES[:-1] + np.minimum(U_EDGES[1:], 16000))
    print("\n経験バリオグラム γ(Δv, u_rel) [ft²]（下段=ペア数）")
    hdr = "u_rel\\Δv | " + " ".join(f"{c:7.0f}" for c in dv_c)
    print(hdr); print("-" * len(hdr))
    for u in range(len(u_c)):
        print(f"{u_c[u]:8.0f} | " + " ".join(
            f"{gamma[u, v]:7.1f}" if ct[u, v] else "      -" for v in range(len(dv_c))))
        print(f"{'':8} | " + " ".join(f"{ct[u, v]:7d}" for v in range(len(dv_c))))

    n0, lv, s2 = fit(gamma, ct)
    print(f"\nfit: nugget比 n0={n0:.3f}  側方レンジ lv={lv:.0f}ft")
    print("     s²(u_rel) = " + " ".join(f"{u_c[u]:.0f}ft:{s2[u]:.1f}" for u in range(len(u_c))))

    keep = [u for u in range(len(u_c)) if int(ct[u].sum()) >= MIN_BIN_PAIRS]
    out = {"n0": n0, "lv": lv,
           "u_centers": [float(u_c[u]) for u in keep],
           "s2": [float(s2[u]) for u in keep],
           "dv_edges": DV_EDGES.tolist(), "u_edges": U_EDGES.tolist(),
           "gamma": np.where(np.isnan(gamma), None, gamma).tolist(),
           "counts": ct.tolist()}
    (HERE / "variogram.json").write_text(json.dumps(out, indent=1))
    print(f"saved -> {HERE / 'variogram.json'}")


if __name__ == "__main__":
    main()
