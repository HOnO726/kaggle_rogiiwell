"""validate_nn_dip.py — 平滑化 nn dip 特徴の「特徴だけ予測器」性能を検証

GR 最近傍 typewell TVT から作る dip 推定を平滑化・ロバスト化し、
アンカー(PS直前)相対にして真の dip_resid と突き合わせる。

  est_rel(t) = est(t) - est(a)            （a=ps-1, モデルが行うアンカー相対化と同じ）
  true_rel(t)= dip_true(t) - dip_true(a)
  RMSE(predict region) = 「この特徴をそのままコピーした予測器」の RMSE
                         → モデルの carry/tf RMSE と直接比較できる上限指標

候補 est:
  nn1            : tw_tvt_nn1 - baseline                （既存・生）
  nn1_med{w}     : nn1 の rolling median(w)             （ロバスト平滑）
  nnvote_med{w}  : nn1,nn2 を結合し rolling median(w)   （2候補の voting）

実行:
  cd f_transformer_driftnoise && uv run python validate_nn_dip.py            # 全val
  uv run python validate_nn_dip.py --wells 708caea9 807f0298 fb03ae90
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FEAT_ROOT = REPO_ROOT / "data_rogii" / "features"
VAL_SPLIT = Path(__file__).resolve().parent / "val_wells.json"


def load(wid):
    h = pd.read_csv(FEAT_ROOT / "train" / "horizontal" / f"{wid}__horizontal.csv",
                    usecols=["baseline_TVT", "dip_resid", "tw_tvt_nn1", "tw_tvt_nn2",
                             "ps_idx", "gr_missing"])
    return h


def med(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=max(3, w // 5)).median().to_numpy()


def anchor_rmse(est, dip_true, a, ps, n):
    """アンカー a 相対化して predict 区間 [ps,n) の RMSE。a 近傍の値でアンカー推定を安定化。"""
    # アンカー値: a 近傍 ±20 点の median（1点ノイズ回避）
    lo, hi = max(0, a - 20), min(len(est), a + 1)
    ea = np.nanmedian(est[lo:hi])
    ta = dip_true[a]
    er = est[ps:n] - ea
    tr = dip_true[ps:n] - ta
    m = ~(np.isnan(er) | np.isnan(tr))
    if m.sum() == 0:
        return float("nan")
    d = er[m] - tr[m]
    return float(np.sqrt(np.mean(d * d)))


def process(wid, windows=(51, 101, 201)):
    h = load(wid)
    base = h["baseline_TVT"].to_numpy(float)
    dip_true = h["dip_resid"].to_numpy(float)
    nn1 = h["tw_tvt_nn1"].to_numpy(float) - base
    nn2 = h["tw_tvt_nn2"].to_numpy(float) - base
    ps = int(h["ps_idx"].iloc[0]); n = len(base); a = ps - 1
    if a < 1 or n - ps < 10:
        return None
    out = {"wid": wid, "ps": ps, "n": n, "predlen": n - ps}
    out["nn1"] = anchor_rmse(nn1, dip_true, a, ps, n)
    for w in windows:
        out[f"nn1_med{w}"] = anchor_rmse(med(nn1, w), dip_true, a, ps, n)
    # voting: nn1,nn2 を点ごとに平均してから median
    vote = np.nanmean(np.stack([nn1, nn2]), axis=0)
    for w in windows:
        out[f"vote_med{w}"] = anchor_rmse(med(vote, w), dip_true, a, ps, n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", nargs="*", default=None)
    args = ap.parse_args()
    if args.wells:
        wells = args.wells
    else:
        wells = json.loads(VAL_SPLIT.read_text())["val"]

    rows = []
    for wid in wells:
        try:
            r = process(wid)
            if r:
                rows.append(r)
        except Exception as e:
            print(f"[err] {wid}: {e}")
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("wid", "ps", "n", "predlen")]

    if len(df) <= 12:
        print(df[["wid", "predlen"] + cols].round(1).to_string(index=False))

    # 点数加重平均（RMSE は SE を predlen で重み付け → sqrt(sum(w*rmse^2)/sum(w))）
    w = df["predlen"].to_numpy(float)
    print("\n=== val 全体: アンカー相対 dip RMSE(ft) ===")
    print(f"{'estimator':>14} {'pt-weighted':>12} {'median-well':>12} {'p90-well':>10}")
    for c in cols:
        v = df[c].to_numpy(float)
        m = ~np.isnan(v)
        ptw = np.sqrt(np.sum(w[m] * v[m] ** 2) / np.sum(w[m]))
        print(f"{c:>14} {ptw:12.1f} {np.nanmedian(v):12.1f} {np.nanpercentile(v,90):10.1f}")
    print("\n(参考) モデル carry: pt-weighted ~17.7ft, tf ~11.3ft")


if __name__ == "__main__":
    main()
