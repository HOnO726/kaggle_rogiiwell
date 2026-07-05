"""ensemble_eval.py — k_（offset attention）と i_（offset 特徴）の異アーキ・アンサンブル評価

dump_carry.py が書き出した carry 予測（npz）を組み合わせ、pt-weighted RMSE(154坑井) で
各構成を比較する。GPU 不要・数秒で完了。

構成:
  - 単体: i_ / i_s43 / k_
  - 同アーキ ens: i_ens2 = avg(i_, i_s43)（+tier_tuned で 13.54 の再現サニティ）
  - 異アーキ ens: k_ × i_ の重み grid、3 モデル平均
  - 各 ens + 距離ティア offset ブレンド（重みを 0/0.25/0.5/1.0 倍にスケール）

実行: cd k_offset_attention && uv run python ensemble_eval.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_DUMP = HERE / "carry_dump.npz"
K43_DUMP = HERE / "carry_dump_s43.npz"
I_DUMP = HERE.parent / "i_transformer_offset" / "carry_dump.npz"
I43_DUMP = HERE.parent / "i_transformer_offset" / "carry_dump_s43.npz"


def load(path):
    z = np.load(path)
    wids = sorted({k.rsplit("_", 1)[0] for k in z.files})
    return z, wids


def w_tier_tuned(d):
    return 1.0 if d < 300 else 0.7 if d < 600 else 0.4 if d < 1000 else 0.15


def main():
    zk, wids = load(K_DUMP)
    zk43, _ = load(K43_DUMP)
    zi, wids_i = load(I_DUMP)
    zi43, _ = load(I43_DUMP)
    assert wids == wids_i, "val 分割が i_/k_ で不一致"

    # 転写 dip の一致検証（i_/k_ で同一プール・同一パラメータのはず）
    diff = max(float(np.nanmax(np.abs(zk[f"{w}_offdip"] - zi[f"{w}_offdip"])))
               for w in wids[:10])
    print(f"off_dip i_/k_ max diff (10 wells) = {diff:.2e}")

    def evaluate(fn):
        """fn(wid) -> pred dip 配列(全長)。予測区間の pt-weighted RMSE を返す。"""
        se = n = 0.0
        for wid in wids:
            true = zk[f"{wid}_true"]
            ps = int(zk[f"{wid}_meta"][0])
            gt = true[ps:]
            valid = ~np.isnan(gt)
            if not valid.any():
                continue
            d = fn(wid)[ps:][valid] - gt[valid]
            se += float(np.sum(d * d)); n += int(valid.sum())
        return math.sqrt(se / n)

    def blended(base_fn, tier_scale):
        """base の carry に距離ティア offset ブレンド（重み×tier_scale）を重ねる。"""
        def fn(wid):
            pr = base_fn(wid)
            ps = int(zk[f"{wid}_meta"][0])
            cov, dist = zk[f"{wid}_meta"][1], zk[f"{wid}_meta"][2]
            if cov < 0.5 or tier_scale == 0.0:
                return pr
            true = zk[f"{wid}_true"]
            off = zk[f"{wid}_offdip"]
            off_anch = off - off[ps - 1] + true[ps - 1]
            wt = w_tier_tuned(float(dist)) * tier_scale
            out = pr.copy()
            out[ps:] = (1 - wt) * pr[ps:] + wt * off_anch[ps:]
            return out
        return fn

    p_k = lambda wid: zk[f"{wid}_pred"]
    p_k43 = lambda wid: zk43[f"{wid}_pred"]
    p_i = lambda wid: zi[f"{wid}_pred"]
    p_i43 = lambda wid: zi43[f"{wid}_pred"]

    def mix(fns, ws):
        return lambda wid: sum(w * f(wid) for f, w in zip(fns, ws))

    bases = {
        "i_": p_i,
        "k_": p_k,
        "k_s43": p_k43,
        "i_ens2": mix([p_i, p_i43], [0.5, 0.5]),
        "k_ens2": mix([p_k, p_k43], [0.5, 0.5]),
        "k+i (50/50)": mix([p_k, p_i], [0.5, 0.5]),
        "k+i+i43 (1:1:1)": mix([p_k, p_i, p_i43], [1 / 3, 1 / 3, 1 / 3]),
        "k2+i (1:1:2)": mix([p_k, p_k43, p_i], [0.25, 0.25, 0.5]),
        "k2+i2 (1:1:1:1)": mix([p_k, p_k43, p_i, p_i43], [0.25] * 4),
        "k2+i2 (3:3:2:2)": mix([p_k, p_k43, p_i, p_i43], [0.3, 0.3, 0.2, 0.2]),
        "k2+i2 (2:2:1:1)": mix([p_k, p_k43, p_i, p_i43], [1 / 3, 1 / 3, 1 / 6, 1 / 6]),
    }

    print(f"\n{'base':>18} | {'+0':>7} {'tier×0.25':>9} {'tier×0.5':>8} {'tier×1.0':>8}")
    print("-" * 60)
    for name, fn in bases.items():
        row = [evaluate(blended(fn, s)) for s in (0.0, 0.25, 0.5, 1.0)]
        print(f"{name:>18} | {row[0]:7.2f} {row[1]:9.2f} {row[2]:8.2f} {row[3]:8.2f}")
    print("\n(参考) i_ ens2+tier_tuned=13.54 が現行ベスト（提出構成）")


if __name__ == "__main__":
    main()
