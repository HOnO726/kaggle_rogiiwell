"""validate_dtw.py — 制約付き DTW（dip 状態空間の Viterbi DP）の安価検証

MODEL_OPTIONS.md「ハイブリッド 3: 制約付き DTW での絶対アンカー」の検証スクリプト。
GPU 不要・学習不要。採用条件どおり「まず誤差分布を測る」ことが目的。

定式化（古典 DTW との違い）:
  TVT は坑井に沿って非単調（上下動する）ので素朴な単調 DTW は使えない。
  しかし dip_resid = TVT - baseline_TVT は滑らかな量なので、
    状態  = dip 値（0.5ft 刻みのグリッド）
    時間  = 予測区間の horizontal インデックス（stride 間引き）
    放出  = GR 照合コスト  w_gr(t) · (gr_h(t) - gr_tw(baseline(t)+dip))² / σ²
    遷移  = dip の滑らかさ  λ_t · (Δdip)²（1 ステップ ±KMAX 状態まで）
    拘束  = field 事前分布（m_kriging wmean）まわりのハードバンド ±B ＋ 二次ペナルティ
  の Viterbi DP を解く。PS アンカーで状態を固定して出発する（絶対アンカー）。
  経路の連続性が系列全体の GR パターン照合を担う = DTW の趣旨と等価。

過去の失敗への対策:
  - typewell 絶対マッチ（点ごと最近傍）は系統バイアスで失敗済み
    → field/offset 事前分布でバンド拘束（MODEL_OPTIONS の指示）
  - GR 照合の実効相関は r=0.77 が天井 → σ は坑井ごとに既知区間で較正し、
    照合が効かない坑井では自動的に prior に寄るようにする（λ_p, gr_rel 重み）

比較基準（同じ val 154 坑井・pt-weighted RMSE）:
  - anchor 一定 baseline / field prior 単独（本スクリプト内で再計算）
  - k_ carry: 14.44ft / ens+field w0.7: 11.86ft（現ベスト構成）

実行: cd n_dtw && uv run python validate_dtw.py [--limit N] [--dump]
"""
from __future__ import annotations

import argparse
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
from dataset import preload_wells          # noqa: E402  (k_ の loader)
import validate_kriging as vk              # noqa: E402  (m_ の field 予測を再利用)

VAL_SPLIT = K_DIR / "val_wells.json"

# ---- DP パラメータ（固定） ----
STRIDE = 2          # horizontal 点の間引き（経路は最後に線形補間で全点へ戻す）
GRID_H = 0.5        # dip 状態グリッド刻み[ft]
KMAX = 3            # 1 ステップで動ける状態数（±KMAX·GRID_H ft）
E_CLIP = 9.0        # 正規化 GR 照合コストのクリップ（3σ; 外れ値 GR への頑健化）
E_NEUTRAL = 1.0     # typewell TVT 範囲外の状態の中立コスト（=真整列の期待値）
SIG_FLOOR = 0.30    # GR 照合 σ の下限（gr_norm 単位）
STEP_FLOOR = 0.01   # dip 1 ステップ標準偏差の下限[ft]（遷移が凍結しないように）
STEP_CAP = 0.50     # 同上限[ft]
PRIOR_LV, PRIOR_LU = 200.0, 300.0   # field prior（validate_kriging のベスト構成）

# ---- スキーム: (name, B[ft], lam_p, t_scale) ----
#   B       = prior まわりのハードバンド半幅。pure は事実上フリー（anchor 一定が中心）
#   lam_p   = ソフト prior ペナルティ係数（バンド端で lam_p ／点）
#   t_scale = 遷移剛性の倍率（1.0 = 既知区間の dip 荒さに整合）
SCHEMES = [
    ("pure B60", 60.0, 0.00, 1.0),
    ("band8", 8.0, 0.00, 1.0),
    ("band10 soft.5", 10.0, 0.50, 1.0),
    ("band15", 15.0, 0.00, 1.0),
    ("band15 soft.5", 15.0, 0.50, 1.0),
    ("band15 soft1", 15.0, 1.00, 1.0),
    ("band25 soft.5", 25.0, 0.50, 1.0),
]
ALPHAS = (1.0, 0.5, 0.25)   # pred = α·DTW + (1-α)·prior


def field_prior(w, pool, pc, paz, pids, dip_a):
    """field(wmean) 予測を全行に。非カバー点は anchor 一定で埋める。返り値 (prior, covered)。"""
    idx, _d, ca, sa = vk.candidates(w, pool, pc, paz, pids)
    if len(idx):
        F, DV, DU = vk.project_candidates(w, pool, pids, idx, ca, sa)
        if F is not None:
            pr_rel, _sw = vk.predict(F, DV, DU, PRIOR_LV, "wmean", lu=PRIOR_LU)
            pr = pr_rel + dip_a
            cov = ~np.isnan(pr)
            return np.where(cov, pr, dip_a), cov
    return np.full(w.n, dip_a, dtype=np.float64), np.zeros(w.n, dtype=bool)


def gr_sigma(w, tw_t, tw_g):
    """既知区間 [0, ps) で GR 照合残差の σ を較正（gr_rel 重み付き）。"""
    ps = w.ps
    dip_k = w.dip[:ps].astype(np.float64)
    ok = ~np.isnan(dip_k)
    tvt = w.baseline[:ps].astype(np.float64) + dip_k
    inr = ok & (tvt >= tw_t[0]) & (tvt <= tw_t[-1])
    if inr.sum() < 20:
        return 1.0
    r = w.gr_smooth[:ps][inr] - np.interp(tvt[inr], tw_t, tw_g)
    wt = np.maximum(w.gr_rel[:ps][inr], 1e-6)
    sig = math.sqrt(float(np.sum(wt * r * r) / np.sum(wt)))
    return max(sig, SIG_FLOOR)


def dip_step_sigma(w):
    """既知区間の末尾（lateral 部）から dip の 1 サンプル荒さを推定。"""
    tail = w.dip[max(0, w.ps - 2000):w.ps].astype(np.float64)
    tail = tail[~np.isnan(tail)]
    if len(tail) < 50:
        return STEP_FLOOR
    sd = float(np.std(np.diff(tail)))
    return min(max(sd, STEP_FLOOR), STEP_CAP)


def emission(w, idx_dp, grid, tw_t, tw_g, sig):
    """E0[t, s] = gr_rel(t) · clip(残差²/σ², E_CLIP)。範囲外 TVT は中立コスト。"""
    base = w.baseline[idx_dp].astype(np.float64)
    tvt = base[:, None] + grid[None, :]                    # (T, S)
    gm = np.interp(tvt.ravel(), tw_t, tw_g).reshape(tvt.shape)
    r = w.gr_smooth[idx_dp].astype(np.float64)[:, None] - gm
    E = np.minimum(r * r / (sig * sig), E_CLIP)
    E[(tvt < tw_t[0]) | (tvt > tw_t[-1])] = E_NEUTRAL
    return w.gr_rel[idx_dp].astype(np.float64)[:, None] * E


def viterbi(E, grid, s0, prior_dp, B, lam_p, lam_t):
    """バンド拘束付き Viterbi。返り値 = dip 経路（グリッド値, len=T）。"""
    T, S = E.shape
    dev = np.abs(grid[None, :] - prior_dp[:, None])
    Ec = E + lam_p * (dev / B) ** 2
    Ec[dev > B] = np.inf
    offs = np.arange(-KMAX, KMAX + 1)
    pen = lam_t * (offs * GRID_H) ** 2
    cost = np.full(S, np.inf)
    cost[s0] = 0.0
    ptr = np.zeros((T, S), dtype=np.int8)
    C = np.empty((len(offs), S))
    for t in range(T):
        C.fill(np.inf)
        for k, o in enumerate(offs):
            if o == 0:
                C[k] = cost + pen[k]
            elif o > 0:
                C[k, o:] = cost[:S - o] + pen[k]
            else:
                C[k, :o] = cost[-o:] + pen[k]
        kb = np.argmin(C, axis=0)
        cost = C[kb, np.arange(S)] + Ec[t]
        if not np.isfinite(cost).any():        # バンドが跳んで経路が途切れた → 再アンカー
            cost = Ec[t].copy()
            kb[:] = KMAX                        # offset 0
        ptr[t] = kb
    s = int(np.argmin(cost))
    path = np.empty(T, dtype=np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(offs[ptr[t, s]])
        s = min(max(s, 0), S - 1)
    return grid[path]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="val 坑井数を制限（スモーク用）")
    ap.add_argument("--dump", action="store_true", help="ベストスキームの DTW 予測を npz 保存")
    args = ap.parse_args()

    split = json.loads(VAL_SPLIT.read_text())
    print("loading wells ...")
    pool = preload_wells(split["train"], "train")
    store = preload_wells(split["val"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    eval_ids = [wid for wid in sorted(store) if store[wid].n - store[wid].ps >= 1]
    if args.limit:
        eval_ids = eval_ids[:args.limit]

    B_max = max(s[1] for s in SCHEMES)
    zero = lambda: {"se": 0.0, "n": 0, "se_c": 0.0, "n_c": 0, "se_u": 0.0, "n_u": 0}
    acc = {(s[0], a): zero() for s in SCHEMES for a in ALPHAS}
    base_acc, prior_acc = zero(), zero()
    wrmse = {s[0]: [] for s in SCHEMES}       # (dtw_rmse, prior_rmse) per well
    abs_err = {s[0]: [] for s in SCHEMES}     # α=1 の点誤差（分布用）
    prior_abs = []                            # prior の点誤差（分布比較用）
    dump = {}

    for wi, wid in enumerate(eval_ids):
        w = store[wid]
        ps, n = w.ps, w.n
        gt = w.dip[ps:n].astype(np.float64)
        valid = ~np.isnan(gt)
        if not valid.any():
            continue
        dip_a = float(w.dip[ps - 1]) if not np.isnan(w.dip[ps - 1]) else 0.0

        prior, cov = field_prior(w, pool, pc, paz, pids, dip_a)
        prior_p, cov_p = prior[ps:n], cov[ps:n]

        def add(d, pred):
            dd = pred[valid] - gt[valid]
            d["se"] += float(np.sum(dd * dd)); d["n"] += int(valid.sum())
            for m, k in ((cov_p, "c"), (~cov_p, "u")):
                mm = valid & m
                if mm.any():
                    e = pred[mm] - gt[mm]
                    d[f"se_{k}"] += float(np.sum(e * e)); d[f"n_{k}"] += int(mm.sum())

        add(base_acc, np.full(n - ps, dip_a))
        add(prior_acc, prior_p)
        prior_abs.append(np.abs(prior_p[valid] - gt[valid]))

        # typewell（TVT 昇順に整列）と較正
        order = np.argsort(w.tw_tvt)
        tw_t = w.tw_tvt[order].astype(np.float64)
        tw_g = w.tw_gr_smooth[order].astype(np.float64)
        sig = gr_sigma(w, tw_t, tw_g)
        sd_step = dip_step_sigma(w) * STRIDE
        lam_t_base = 1.0 / (2.0 * sd_step * sd_step)

        idx_dp = np.arange(ps, n, STRIDE)
        prior_dp = prior[idx_dp]
        lo = min(float(prior_dp.min()) - B_max, dip_a) - 5.0
        hi = max(float(prior_dp.max()) + B_max, dip_a) + 5.0
        grid = np.arange(lo, hi + GRID_H, GRID_H)
        s0 = int(np.argmin(np.abs(grid - dip_a)))
        E0 = emission(w, idx_dp, grid, tw_t, tw_g, sig)

        prior_rmse = float(np.sqrt(np.mean((prior_p[valid] - gt[valid]) ** 2)))
        for name, B, lam_p, ts in SCHEMES:
            # pure は prior に依存しないバンド（anchor 一定中心の広帯域）
            pd = np.full(len(idx_dp), dip_a) if name.startswith("pure") else prior_dp
            path = viterbi(E0, grid, s0, pd, B, lam_p, ts * lam_t_base)
            dtw = np.interp(np.arange(ps, n, dtype=np.float64), idx_dp, path)
            for a in ALPHAS:
                add(acc[(name, a)], a * dtw + (1.0 - a) * prior_p)
            err = dtw[valid] - gt[valid]
            abs_err[name].append(np.abs(err))
            wrmse[name].append((float(np.sqrt(np.mean(err * err))), prior_rmse))
            if args.dump and name == "band15 soft.5":
                dump[wid] = dtw.astype(np.float32)
        if (wi + 1) % 20 == 0:
            print(f"  {wi + 1}/{len(eval_ids)} wells done")

    def rmse(d, k=""):
        s, m = d[f"se{k}" if k else "se"], d[f"n{k}" if k else "n"]
        return math.sqrt(s / m) if m else float("nan")

    print(f"\nval wells={len(eval_ids)}  "
          f"(covered pts={base_acc['n_c']}, uncovered pts={base_acc['n_u']})")
    pae = np.concatenate(prior_abs)
    pp50, pp90 = np.percentile(pae, [50, 90])
    print(f"baseline(anchor一定) = {rmse(base_acc):.2f}ft")
    print(f"field prior 単独     = {rmse(prior_acc):.2f}ft  "
          f"(covered {rmse(prior_acc, '_c'):.2f} / uncovered {rmse(prior_acc, '_u'):.2f} / "
          f"p50 {pp50:.2f} / p90 {pp90:.2f})")
    print("(参考) k_ carry: 14.44 / ens+field 現ベスト: 11.86\n")
    hdr = (f"{'scheme':>16} | " + " | ".join(f"α={a:>4}" for a in ALPHAS)
           + " |  cov  | uncov | p50/p90(α=1) | wells +/-")
    print(hdr)
    print("-" * len(hdr))
    for name, *_ in SCHEMES:
        cells = " | ".join(f"{rmse(acc[(name, a)]):6.2f}" for a in ALPHAS)
        d1 = acc[(name, 1.0)]
        ae = np.concatenate(abs_err[name])
        p50, p90 = np.percentile(ae, [50, 90])
        wins = sum(1 for d, p in wrmse[name] if d < p - 0.05)
        loss = sum(1 for d, p in wrmse[name] if d > p + 0.05)
        print(f"{name:>16} | {cells} | {rmse(d1, '_c'):5.2f} | {rmse(d1, '_u'):5.2f} | "
              f"{p50:5.2f}/{p90:5.2f}  | {wins:3d}/{loss:3d}")

    if args.dump and dump:
        out = HERE / "dtw_dump.npz"
        np.savez_compressed(out, **dump)
        print(f"\nsaved {len(dump)} wells -> {out}")


if __name__ == "__main__":
    main()
