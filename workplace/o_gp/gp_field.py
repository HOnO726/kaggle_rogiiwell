"""gp_field.py — ordinary kriging による dip 場の事後平均＋分散（本式化の②）

m_kriging の predict()（指数重み平均）の drop-in 置換。違いは:
  1. サンプル間共分散 C_jk を解く → 密集した近傍の冗長性を自動減重
  2. 事後分散 σ²(t) を返す → ブレンド重みの原理的な入力
  3. 共分散はデータから推定したバリオグラム（variogram.json）を使用

モデル（variogram.py の分離型 fit と対応）:
  C_jk = s²(u_rel)·(1-n0)·exp(-|dv_j - dv_k|/lv) + δ_jk·[s²·n0 + s²·(du_j/du0)²]
  c0_j = s²(u_rel)·(1-n0)·exp(-|dv_j|/lv)
  du0: 外挿サンプル（u 範囲外を端値クランプ）のノイズ膨張スケール。
       du0=None で strict（外挿サンプルを実質除外 = diag に 1e12 を加算）。
  OK 系: [[C, 1], [1ᵀ, 0]]·[λ; μ] = [c0; 1] を点ごとにバッチ solve。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N0_FLOOR = 0.02
MMAX = 24            # 1 点あたりの最大サンプル数（|dv| 最近傍で選抜）


def load_params(path: Path | None = None) -> dict:
    p = json.loads((path or HERE / "variogram.json").read_text())
    return {"n0": max(float(p["n0"]), N0_FLOOR), "lv": float(p["lv"]),
            "u_centers": np.array(p["u_centers"], dtype=np.float64),
            "s2": np.array(p["s2"], dtype=np.float64)}


def ok_predict(F, DV, DU, u_rel, params, du0=None, mmax=MMAX):
    """点ごと ordinary kriging。返り値 (mean, var, strict_cov)。

    F/DV/DU: project_candidates の出力 (T, M)。u_rel: |u_t - u_a| (T,)。
    mean/var はアンカー相対（呼び出し側で + dip_a）。strict_cov = du==0 サンプルが
    1 本以上ある点（du0=None のとき mean は strict_cov 外で NaN）。
    """
    T, M = F.shape
    n0, lv = params["n0"], params["lv"]
    s2t = np.interp(u_rel, params["u_centers"], params["s2"])
    s2t = np.maximum(s2t, 1e-3)

    if M > mmax:                                    # |dv| 最近傍 mmax 本に選抜
        sel = np.argpartition(np.abs(DV), mmax - 1, axis=1)[:, :mmax]
        rows = np.arange(T)[:, None]
        F, DV, DU = F[rows, sel], DV[rows, sel], DU[rows, sel]
        M = mmax

    strict_cov = (DU <= 0.0).any(axis=1)
    sep = np.abs(DV[:, :, None] - DV[:, None, :])           # (T, M, M)
    C = (1.0 - n0) * np.exp(-sep / lv)
    diag = n0 + 1e-6 + (1e12 if du0 is None else 0.0) * (DU > 0)
    if du0 is not None:
        diag = diag + (DU / du0) ** 2
    C = C + np.einsum("tj,jk->tjk", diag, np.eye(M))
    c0 = (1.0 - n0) * np.exp(-np.abs(DV) / lv)              # (T, M)

    A = np.zeros((T, M + 1, M + 1))
    A[:, :M, :M] = C
    A[:, M, :M] = 1.0
    A[:, :M, M] = 1.0
    b = np.concatenate([c0, np.ones((T, 1))], axis=1)[:, :, None]
    try:
        sol = np.linalg.solve(A, b)[:, :, 0]
    except np.linalg.LinAlgError:                            # 特異系 → jitter 増しで再試行
        A[:, :M, :M] += 1e-4 * np.eye(M)
        sol = np.linalg.solve(A, b)[:, :, 0]
    lam, mu = sol[:, :M], sol[:, M]

    mean = np.einsum("tj,tj->t", lam, np.nan_to_num(F))
    var = s2t * np.maximum(1.0 - np.einsum("tj,tj->t", lam, c0) - mu, 1e-4)
    if du0 is None:
        mean = np.where(strict_cov, mean, np.nan)
        var = np.where(strict_cov, var, np.nan)
    return mean, var, strict_cov
