"""sig_match_proto.py — GR signature マッチによる dip 推定の検証プロト（学習前の決定ゲート）

各 horizontal 点 t について、局所窓 [t-W, t+W] の GR signature を typewell GR(TVT) に対し
  dip_hyp(i) = delta + s * (MD[i]-MD[t])     （delta=絶対dipオフセット, s=見かけdip傾き）
  TVT_hyp(i) = baseline_TVT[i] + dip_hyp(i)
として当てはめ、g[i] と tw_gr(TVT_hyp[i]) の正規化相互相関(NCC)を最大化する (delta, s) を探索。
  dip_sig(t)  = delta_best     （その点の絶対 dip 推定）
  slope_sig(t)= s_best         （見かけ dip 傾き = モデルが過小予測している量）
  conf(t)     = NCC_best        （信頼度: ピークの鋭さ/高さ）

比較対象:
  dip_nn1  = tw_tvt_nn1 - baseline_TVT            （既存の点ごと最近傍 dip）
  dip_nn1s = dip_nn1 の rolling median            （voting で平滑化）

真の dip_resid と比べ、signature マッチが nn を上回るかを RMSE/相関で判定し、散布図/系列図を出す。

実行:
  cd f_transformer_driftnoise && uv run python sig_match_proto.py
  uv run python sig_match_proto.py --wells 708caea9 807f0298 --stride 15
出力: f_transformer_driftnoise/sigproto_viz/{wid}.png  と要約表
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FEAT_ROOT = REPO_ROOT / "data_rogii" / "features"
OUT_DIR = Path(__file__).resolve().parent / "sigproto_viz"

# 最悪坑井（diagnose/visualize より）＋ 比較用に普通の坑井
WORST = ["708caea9", "6767c111", "807f0298", "fb03ae90", "d7eb0be8", "bffe3082", "727a3a10"]
NORMAL = ["02e7fe5a", "10a1281a"]   # carry が小さめだった坑井（健全例）


def load_well(wid: str):
    h = pd.read_csv(FEAT_ROOT / "train" / "horizontal" / f"{wid}__horizontal.csv")
    tw = pd.read_csv(FEAT_ROOT / "train" / "typewell" / f"{wid}__typewell.csv")
    d = dict(
        MD=h["MD"].to_numpy(float),
        gr=h["gr_norm"].to_numpy(float),
        gr_missing=h["gr_missing"].to_numpy(float),
        base=h["baseline_TVT"].to_numpy(float),
        dip_true=h["dip_resid"].to_numpy(float),
        nn1=h["tw_tvt_nn1"].to_numpy(float),
        ps=int(h["ps_idx"].iloc[0]),
        tw_tvt=tw["TVT"].to_numpy(float),
        tw_gr=tw["gr_norm"].to_numpy(float),
    )
    # typewell を TVT 昇順に整列（interp 前提）
    order = np.argsort(d["tw_tvt"])
    d["tw_tvt"] = d["tw_tvt"][order]
    d["tw_gr"] = d["tw_gr"][order]
    return d


def signature_match(d, W=80, n_delta=121, delta_max=300.0, n_slope=21, slope_max=0.15,
                    stride=10, min_inrange=0.8):
    """各 stride 点で (delta, slope) を NCC 最大化探索。評価点インデックスと推定配列を返す。"""
    MD, gr, base = d["MD"], d["gr"], d["base"]
    tw_tvt, tw_gr = d["tw_tvt"], d["tw_gr"]
    n = len(gr)
    tlo, thi = tw_tvt[0], tw_tvt[-1]
    deltas = np.linspace(-delta_max, delta_max, n_delta)          # (D,)
    slopes = np.linspace(-slope_max, slope_max, n_slope)          # (S,)

    eval_idx = np.arange(0, n, stride)
    dip_sig = np.full(len(eval_idx), np.nan)
    slope_sig = np.full(len(eval_idx), np.nan)
    conf = np.full(len(eval_idx), np.nan)

    for k, t in enumerate(eval_idx):
        s0, s1 = max(0, t - W), min(n, t + W + 1)
        gw = gr[s0:s1]
        # GR が平坦すぎる窓は相関不能 → skip
        if gw.std() < 1e-3:
            continue
        gw_c = gw - gw.mean()
        gw_n = np.sqrt((gw_c * gw_c).sum()) + 1e-9
        mdrel = MD[s0:s1] - MD[t]
        basew = base[s0:s1]
        best = -2.0
        for s in slopes:
            u = basew + s * mdrel                                # (W,)  delta なしの TVT
            # 候補 TVT: (D, W)
            tvt_hyp = u[None, :] + deltas[:, None]
            inrange = (tvt_hyp >= tlo) & (tvt_hyp <= thi)
            twv = np.interp(tvt_hyp.ravel(), tw_tvt, tw_gr).reshape(tvt_hyp.shape)
            # in-range 比率が低い候補は無効化
            frac = inrange.mean(axis=1)
            twc = twv - twv.mean(axis=1, keepdims=True)
            twn = np.sqrt((twc * twc).sum(axis=1)) + 1e-9
            ncc = (twc * gw_c[None, :]).sum(axis=1) / (twn * gw_n)   # (D,)
            ncc[frac < min_inrange] = -2.0
            di = int(np.argmax(ncc))
            if ncc[di] > best:
                best = float(ncc[di])
                dip_sig[k] = deltas[di]
                slope_sig[k] = s
        conf[k] = best
    return eval_idx, dip_sig, slope_sig, conf


def rmse(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() == 0:
        return float("nan")
    d = a[m] - b[m]
    return float(np.sqrt(np.mean(d * d)))


def corr(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def process(wid, stride):
    d = load_well(wid)
    ps, n = d["ps"], len(d["gr"])
    eidx, dip_sig, slope_sig, conf = signature_match(d, stride=stride)

    dip_true_e = d["dip_true"][eidx]
    dip_nn1 = d["nn1"] - d["base"]
    dip_nn1s = pd.Series(dip_nn1).rolling(101, center=True, min_periods=5).median().to_numpy()
    dip_nn1_e = dip_nn1[eidx]
    dip_nn1s_e = dip_nn1s[eidx]

    # 予測区間のみで評価（test 相当）
    pmask = eidx >= ps
    def ev(est):
        return rmse(est[pmask], dip_true_e[pmask]), corr(est[pmask], dip_true_e[pmask])
    r_sig, c_sig = ev(dip_sig)
    r_nn1, c_nn1 = ev(dip_nn1_e)
    r_nn1s, c_nn1s = ev(dip_nn1s_e)
    # conf でフィルタした signature（信頼できる点のみ）
    hi = conf > 0.5
    sig_hi = dip_sig.copy(); sig_hi[~hi] = np.nan
    r_sigh, c_sigh = ev(sig_hi)

    # ---- plot ----
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(eidx, dip_true_e, "k-", lw=1.6, label="true dip_resid")
    ax[0].plot(eidx, dip_nn1s_e, color="tab:gray", lw=1.0, alpha=0.7,
               label=f"dip_nn1 smooth (rmse={r_nn1s:.1f} r={c_nn1s:.2f})")
    ax[0].scatter(eidx, dip_sig, s=10, c=conf, cmap="viridis", vmin=0, vmax=1,
                  label=f"dip_sig (rmse={r_sig:.1f} r={c_sig:.2f})")
    ax[0].scatter(eidx[hi], dip_sig[hi], s=28, facecolors="none", edgecolors="red",
                  lw=0.6, label=f"conf>0.5 (rmse={r_sigh:.1f} r={c_sigh:.2f})")
    ax[0].axvline(ps, color="red", ls="--", lw=1.0)
    ax[0].set_ylabel("dip_resid (ft)")
    ax[0].legend(loc="best", fontsize=8)
    ax[0].set_title(f"{wid}  ps={ps} n={n}  |  sig vs nn1s vs true (predict region)")

    ax[1].plot(eidx, conf, color="tab:purple", lw=0.8)
    ax[1].axhline(0.5, color="gray", ls=":", lw=0.8)
    ax[1].axvline(ps, color="red", ls="--", lw=1.0)
    ax[1].set_ylabel("NCC conf"); ax[1].set_xlabel("point index"); ax[1].set_ylim(-0.1, 1.05)

    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUT_DIR / f"{wid}.png", dpi=110)
    plt.close(fig)

    return dict(wid=wid, ps=ps, n=n,
                r_sig=r_sig, c_sig=c_sig, r_sigh=r_sigh, c_sigh=c_sigh,
                r_nn1=r_nn1, c_nn1=c_nn1, r_nn1s=r_nn1s, c_nn1s=c_nn1s,
                conf_med=float(np.nanmedian(conf[pmask])) if pmask.any() else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wells", nargs="*", default=WORST + NORMAL)
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args()

    rows = []
    for wid in args.wells:
        try:
            rows.append(process(wid, args.stride))
            r = rows[-1]
            print(f"{wid}: sig rmse={r['r_sig']:5.1f}(r={r['c_sig']:+.2f})  "
                  f"sig|conf>.5 rmse={r['r_sigh']:5.1f}(r={r['c_sigh']:+.2f})  "
                  f"nn1s rmse={r['r_nn1s']:5.1f}(r={r['c_nn1s']:+.2f})  "
                  f"conf_med={r['conf_med']:.2f}")
        except Exception as e:
            print(f"[err] {wid}: {e}")

    if rows:
        df = pd.DataFrame(rows)
        print("\n=== 予測区間での dip 推定 RMSE(ft) / 相関 r （小RMSE・高r ほど良い）===")
        print(df[["wid", "r_sig", "c_sig", "r_sigh", "c_sigh", "r_nn1s", "c_nn1s", "conf_med"]]
              .to_string(index=False))
        print(f"\nmean: sig={df.r_sig.mean():.1f}  sig|conf>.5={df.r_sigh.mean():.1f}  "
              f"nn1s={df.r_nn1s.mean():.1f}")


if __name__ == "__main__":
    main()
