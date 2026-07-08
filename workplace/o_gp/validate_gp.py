"""validate_gp.py — ordinary kriging（GP 主体化）の val 154 坑井検証

比較の軸（すべて同一 val・同一 pt-weighted RMSE）:
  A. field 単独: wmean（現行, LV=200 手調整）vs OK（バリオグラム由来）
     - strict カバー点（du==0 サンプルあり, 点の ~86%）
     - 外挿のみ点（strict NaN & 候補あり, ~3%）
  B. end-to-end: モデル ens（k+ln+i+i43 = 現ベスト 11.86 構成）とのブレンド
     1. 現行レシピ再現（wmean, strict w=0.7 / 外挿のみ w=0.3）
     2. 同レシピの field を OK に置換
     3. 分散ブレンド w(t) = σ_m² / (σ_m² + σ²_OK(t))（手調整二段重みの置換）
  C. σ_OK のキャリブレーション（予測 σ ビンごとの実 RMSE）→ ブレンダー入力の妥当性

出力: gp_dump.npz（wid ごとの OK 平均・分散, LGBM ブレンダー/提出パイプライン用）

実行: cd o_gp && uv run python validate_gp.py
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
M_DIR = HERE.parent / "m_kriging"
sys.path.insert(0, str(K_DIR))
sys.path.insert(0, str(M_DIR))
from dataset import preload_wells                                  # noqa: E402
from validate_kriging import candidates, project_candidates, predict  # noqa: E402
from gp_field import load_params, ok_predict                       # noqa: E402

DU0_EXT = 300.0      # OK 外挿サンプルのノイズ膨張スケール[ft]
SIGMA_M_GRID = (8.0, 10.0, 12.0, 14.0)   # モデル ens の誤差スケール仮定[ft]
SIG_EDGES = np.array([0, 3, 6, 10, 15, 25, 1e9])


def main():
    split = json.loads((K_DIR / "val_wells.json").read_text())
    params = load_params()
    zk = np.load(K_DIR / "carry_dump.npz")
    zi = np.load(I_DIR / "carry_dump.npz")
    zi43 = np.load(I_DIR / "carry_dump_s43.npz")
    zln = np.load(L_DIR / "carry_dump_noaug.npz")
    wids = sorted({k.rsplit("_", 1)[0] for k in zk.files if k.endswith("_pred")})

    print("loading wells ...")
    pool = preload_wells(split["train"], "train")
    store = preload_wells(split["val"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    wm_s, wm_e = {}, {}          # wmean strict / ext（現行）
    ok_s, ok_e, ok_v = {}, {}, {}  # OK strict / ext（du0 膨張）/ 事後分散(ext)
    for wi, wid in enumerate(wids):
        w = store[wid]
        n, ps = w.n, w.ps
        dip_a = float(w.dip[ps - 1]) if not np.isnan(w.dip[ps - 1]) else 0.0
        idx, _d, ca, sa = candidates(w, pool, pc, paz, pids)
        F, DV, DU = (project_candidates(w, pool, pids, idx, ca, sa)
                     if len(idx) else (None, None, None))
        if F is None:
            wm_s[wid] = wm_e[wid] = ok_s[wid] = ok_e[wid] = np.full(n, np.nan)
            ok_v[wid] = np.full(n, np.nan)
            continue
        ut = w.X * ca + w.Y * sa
        u_rel = np.abs(ut - float(ut[ps - 1]))
        p1, _ = predict(F, DV, DU, 200.0, "wmean", lu=1e-6)
        p2, _ = predict(F, DV, DU, 200.0, "wmean", lu=150.0)
        wm_s[wid], wm_e[wid] = p1 + dip_a, p2 + dip_a
        m1, _v1, _cov = ok_predict(F, DV, DU, u_rel, params, du0=None)
        m2, v2, _ = ok_predict(F, DV, DU, u_rel, params, du0=DU0_EXT)
        ok_s[wid], ok_e[wid], ok_v[wid] = m1 + dip_a, m2 + dip_a, v2
        if (wi + 1) % 40 == 0:
            print(f"  {wi + 1}/{len(wids)} wells")

    ens = {wid: (zk[f"{wid}_pred"] + zln[f"{wid}_pred"] + zi[f"{wid}_pred"]
                 + zi43[f"{wid}_pred"]).astype(np.float64) / 4.0 for wid in wids}

    def acc_rmse(pairs):
        se = sum(p[0] for p in pairs); k = sum(p[1] for p in pairs)
        return math.sqrt(se / k) if k else float("nan"), k

    # ---- A. field 単独（strict カバー点 / 外挿のみ点） ----
    stats = {k: [] for k in ("wm_strict", "ok_strict", "wm_extonly", "ok_extonly")}
    for wid in wids:
        gt = zk[f"{wid}_true"].astype(np.float64)
        ps = int(zk[f"{wid}_meta"][0])
        valid = ~np.isnan(gt)
        valid[:ps] = False
        ms = valid & ~np.isnan(wm_s[wid])
        me = valid & np.isnan(wm_s[wid]) & ~np.isnan(wm_e[wid])
        for key, f, m in (("wm_strict", wm_s, ms), ("ok_strict", ok_s, ms),
                          ("wm_extonly", wm_e, me), ("ok_extonly", ok_e, me)):
            if m.any():
                d = f[wid][m] - gt[m]
                stats[key].append((float(np.sum(d * d)), int(m.sum())))
    r_ws, n_s = acc_rmse(stats["wm_strict"])
    r_os, _ = acc_rmse(stats["ok_strict"])
    r_we, n_e = acc_rmse(stats["wm_extonly"])
    r_oe, _ = acc_rmse(stats["ok_extonly"])
    print(f"\n--- A. field 単独 ---")
    print(f"strict カバー点 ({n_s} pts): wmean {r_ws:.2f}  vs  OK {r_os:.2f}")
    print(f"外挿のみ点     ({n_e} pts): wmean {r_we:.2f}  vs  OK {r_oe:.2f}")

    # ---- B. end-to-end ブレンド ----
    def evaluate(fn):
        pairs = []
        for wid in wids:
            gt = zk[f"{wid}_true"].astype(np.float64)
            ps = int(zk[f"{wid}_meta"][0])
            valid = ~np.isnan(gt); valid[:ps] = False
            if not valid.any():
                continue
            d = fn(wid)[valid] - gt[valid]
            pairs.append((float(np.sum(d * d)), int(valid.sum())))
        return acc_rmse(pairs)[0]

    def recipe(strict, ext):
        def fn(wid):
            pr = ens[wid].copy()
            s, e = strict[wid], ext[wid]
            ms = ~np.isnan(s)
            me = np.isnan(s) & ~np.isnan(e)
            pr[ms] = 0.3 * pr[ms] + 0.7 * s[ms]
            pr[me] = 0.7 * pr[me] + 0.3 * e[me]
            return pr
        return fn

    def var_blend(sigma_m):
        sm2 = sigma_m * sigma_m
        def fn(wid):
            pr = ens[wid].copy()
            f, v = ok_e[wid], ok_v[wid]
            m = ~np.isnan(f)
            wt = sm2 / (sm2 + v[m])
            pr[m] = (1 - wt) * pr[m] + wt * f[m]
            return pr
        return fn

    print(f"\n--- B. end-to-end（ens = k+ln+i+i43） ---")
    print(f"ens 単独                    : {evaluate(lambda w: ens[w]):.2f}")
    print(f"現行レシピ（wmean 0.7/0.3） : {evaluate(recipe(wm_s, wm_e)):.2f}   (参考: 11.86)")
    print(f"OK 置換（同レシピ）         : {evaluate(recipe(ok_s, ok_e)):.2f}")
    for sm in SIGMA_M_GRID:
        print(f"分散ブレンド σ_m={sm:4.1f}       : {evaluate(var_blend(sm)):.2f}")

    # ---- C. σ_OK キャリブレーション ----
    se_b = np.zeros(len(SIG_EDGES) - 1); n_b = np.zeros(len(SIG_EDGES) - 1, dtype=np.int64)
    sig_sum = np.zeros(len(SIG_EDGES) - 1)
    for wid in wids:
        gt = zk[f"{wid}_true"].astype(np.float64)
        ps = int(zk[f"{wid}_meta"][0])
        valid = ~np.isnan(gt); valid[:ps] = False
        m = valid & ~np.isnan(ok_e[wid])
        if not m.any():
            continue
        sig = np.sqrt(ok_v[wid][m])
        err = ok_e[wid][m] - gt[m]
        b = np.clip(np.searchsorted(SIG_EDGES, sig, side="right") - 1, 0, len(se_b) - 1)
        np.add.at(se_b, b, err * err)
        np.add.at(n_b, b, 1)
        np.add.at(sig_sum, b, sig)
    print(f"\n--- C. σ_OK キャリブレーション（OK ext, covered 点） ---")
    print(f"{'σ_pred bin':>12} | {'mean σ':>7} | {'実RMSE':>7} | {'ratio':>6} | {'点数':>8}")
    for i in range(len(se_b)):
        if n_b[i] == 0:
            continue
        ms = sig_sum[i] / n_b[i]
        rm = math.sqrt(se_b[i] / n_b[i])
        lo, hi = SIG_EDGES[i], SIG_EDGES[i + 1]
        hi_s = f"{hi:.0f}" if hi < 1e8 else "inf"
        print(f"{lo:5.0f}-{hi_s:>5} | {ms:7.2f} | {rm:7.2f} | {rm / ms:6.2f} | {n_b[i]:8d}")

    dump = {}
    for wid in wids:
        dump[f"{wid}_oks"] = ok_s[wid].astype(np.float32)
        dump[f"{wid}_oke"] = ok_e[wid].astype(np.float32)
        dump[f"{wid}_okv"] = ok_v[wid].astype(np.float32)
    np.savez_compressed(HERE / "gp_dump.npz", **dump)
    print(f"\nsaved -> {HERE / 'gp_dump.npz'}")


if __name__ == "__main__":
    main()
