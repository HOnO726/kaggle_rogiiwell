"""blend_lgbm.py — LGBM 学習型ブレンダー（GP 主体化の③ = ROADMAP レバー1）

手調整の二段固定重み（strict 0.7 / 外挿のみ 0.3）を、点ごとの学習された補正に置換する。

定式化（スタッキング）:
  base(t)   = OK 置換レシピの予測（validate_gp で 11.67 = 現ベスト）
  target(t) = true_dip(t) - base(t)（残差）
  features  = 各予測子の base からの差分 + 信頼度系
    [ens-base, oks-base, oke-base, dtw-base, 個別モデルの散らばり,
     σ_OK, u_rel, gr_rel, strict/covered フラグ, sw, 最近傍|dv|, 候補数]
  → pred(t) = base(t) + LGBM(features)

リーク管理: モデル予測は train pool 学習 → val 予測（真に out-of-sample）。
ブレンダー自体は val 154 坑井で **well 単位 GroupKFold(5) の OOF** で評価する
（MODEL_OPTIONS の注意「well 単位 CV で検証すること」に対応）。

実行: cd o_gp && uv run python blend_lgbm.py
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
N_DIR = HERE.parent / "n_dtw"
sys.path.insert(0, str(K_DIR))
sys.path.insert(0, str(M_DIR))
from dataset import preload_wells                                      # noqa: E402
from validate_kriging import candidates, project_candidates, predict  # noqa: E402

FEATS = ["d_ens", "d_oks", "d_oke", "d_dtw", "mspread", "sigma_ok",
         "u_rel", "gr_rel", "strict", "covered", "sw", "nn_dv", "ncand"]
W_STRICT_GRID = (0.6, 0.7, 0.8, 0.9)


def main():
    split = json.loads((K_DIR / "val_wells.json").read_text())
    zk = np.load(K_DIR / "carry_dump.npz")
    zi = np.load(I_DIR / "carry_dump.npz")
    zi43 = np.load(I_DIR / "carry_dump_s43.npz")
    zln = np.load(L_DIR / "carry_dump_noaug.npz")
    zgp = np.load(HERE / "gp_dump.npz")
    zdtw = np.load(N_DIR / "dtw_dump.npz") if (N_DIR / "dtw_dump.npz").exists() else None
    wids = sorted({k.rsplit("_", 1)[0] for k in zk.files if k.endswith("_pred")})

    print("loading wells ...")
    pool = preload_wells(split["train"], "train")
    store = preload_wells(split["val"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    # ---- 点ごとの特徴・target を全 val 坑井から集める ----
    X_rows, y_rows, g_rows, base_rows, seg_rows = [], [], [], [], []
    ok_s_all, ok_e_all = {}, {}
    for wi, wid in enumerate(wids):
        w = store[wid]
        n, ps = w.n, w.ps
        gt = zk[f"{wid}_true"].astype(np.float64)
        valid = ~np.isnan(gt)
        valid[:ps] = False
        if not valid.any():
            continue
        preds = np.stack([zk[f"{wid}_pred"], zln[f"{wid}_pred"],
                          zi[f"{wid}_pred"], zi43[f"{wid}_pred"]]).astype(np.float64)
        ens = preds.mean(0)
        mspread = preds.std(0)
        oks = zgp[f"{wid}_oks"].astype(np.float64)
        oke = zgp[f"{wid}_oke"].astype(np.float64)
        okv = zgp[f"{wid}_okv"].astype(np.float64)
        dtw = np.full(n, np.nan)
        if zdtw is not None and wid in zdtw.files:
            dtw[ps:] = zdtw[wid].astype(np.float64)

        # 幾何・信頼度系（validate_gp と同じ前処理）
        idx, _d, ca, sa = candidates(w, pool, pc, paz, pids)
        FDD = (project_candidates(w, pool, pids, idx, ca, sa)
               if len(idx) else (None, None, None))
        sw = np.zeros(n)
        nn_dv = np.full(n, 3000.0)
        ncand = np.zeros(n)
        if FDD[0] is not None:
            F, DV, DU = FDD
            _, sw = predict(F, DV, DU, 200.0, "wmean", lu=150.0)
            strict_m = DU <= 0.0
            absdv = np.where(strict_m, np.abs(DV), np.inf)
            nn = absdv.min(axis=1)
            nn_dv = np.where(np.isfinite(nn), nn, 3000.0)
            ncand = strict_m.sum(axis=1).astype(np.float64)
        ut = w.X * ca + w.Y * sa
        u_rel = np.abs(ut - float(ut[ps - 1]))

        # base = OK 置換レシピ（strict 0.7 / 外挿のみ 0.3）
        base = ens.copy()
        ms = ~np.isnan(oks)
        me = np.isnan(oks) & ~np.isnan(oke)
        base[ms] = 0.3 * base[ms] + 0.7 * oks[ms]
        base[me] = 0.7 * base[me] + 0.3 * oke[me]
        seg = np.where(ms, 0, np.where(me, 1, 2))   # 0=strict, 1=外挿のみ, 2=非カバー

        t = np.where(valid)[0]
        feat = np.stack([
            ens[t] - base[t], oks[t] - base[t], oke[t] - base[t], dtw[t] - base[t],
            mspread[t], np.sqrt(okv[t]),
            u_rel[t], w.gr_rel[t].astype(np.float64),
            ms[t].astype(np.float64), (~np.isnan(oke[t])).astype(np.float64),
            sw[t], nn_dv[t], ncand[t],
        ], axis=1)
        X_rows.append(feat.astype(np.float32))
        y_rows.append((gt[t] - base[t]).astype(np.float32))
        base_rows.append(base[t].astype(np.float32))
        g_rows.append(np.full(len(t), wi, dtype=np.int32))
        seg_rows.append(seg[t].astype(np.int8))
        ok_s_all[wid], ok_e_all[wid] = oks, oke
        if (wi + 1) % 40 == 0:
            print(f"  {wi + 1}/{len(wids)} wells")

    X = np.concatenate(X_rows)
    y = np.concatenate(y_rows).astype(np.float64)
    base = np.concatenate(base_rows).astype(np.float64)
    groups = np.concatenate(g_rows)
    seg = np.concatenate(seg_rows)
    print(f"points={len(y)}  (strict {int((seg == 0).sum())} / ext-only "
          f"{int((seg == 1).sum())} / uncovered {int((seg == 2).sum())})")

    def rmse(e):
        return float(np.sqrt(np.mean(e * e)))

    print(f"\nbase（OK レシピ 0.7/0.3）: {rmse(y):.2f}")

    # ---- 参考: strict 重みの再チューニング（OK は wmean より強いので 0.7 が最適とは限らない）----
    d_oks, d_ens = X[:, 1].astype(np.float64), X[:, 0].astype(np.float64)
    for wst in W_STRICT_GRID:
        # base の strict 部分を作り直す: pred = wst·oks + (1-wst)·ens
        m = seg == 0
        e = y.copy()
        e[m] = y[m] + base[m] - (wst * (d_oks[m] + base[m]) + (1 - wst) * (d_ens[m] + base[m]))
        print(f"  strict w={wst}: {rmse(e):.2f}")

    # ---- LGBM 残差学習（well 単位 GroupKFold OOF）----
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    params = dict(objective="l2", n_estimators=600, learning_rate=0.04,
                  num_leaves=63, min_child_samples=200, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
                  n_jobs=-1, verbose=-1)
    oof = np.zeros(len(y))
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        mdl = lgb.LGBMRegressor(**params)
        mdl.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
                callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = mdl.predict(X[va], num_iteration=mdl.best_iteration_)
        print(f"  fold{fold}: best_iter={mdl.best_iteration_}  "
              f"fold_rmse={rmse(y[va] - oof[va]):.2f}")

    print(f"\nLGBM ブレンダー OOF 全体: {rmse(y - oof):.2f}  （base {rmse(y):.2f}）")
    for s, name in ((0, "strict"), (1, "外挿のみ"), (2, "非カバー")):
        m = seg == s
        if m.any():
            print(f"  {name:>6}: base {rmse(y[m]):6.2f} → blend {rmse(y[m] - oof[m]):6.2f}"
                  f"  ({int(m.sum())} pts)")

    mdl_full = lgb.LGBMRegressor(**{**params, "n_estimators": 400})
    mdl_full.fit(X, y)
    imp = sorted(zip(FEATS, mdl_full.feature_importances_), key=lambda t: -t[1])
    print("\nfeature importance: " + "  ".join(f"{k}:{v}" for k, v in imp))
    mdl_full.booster_.save_model(str(HERE / "blender_lgbm.txt"))
    print(f"saved -> {HERE / 'blender_lgbm.txt'}")


if __name__ == "__main__":
    main()
