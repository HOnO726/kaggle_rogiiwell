"""blend_eval.py — p_（field 還流）の 154 坑井評価とアンサンブル/OK レシピブレンド

すべて dump 済み npz から計算（well 再ロード不要・数秒）。
  - モデル単体: p_ vs k_ ほか（全 154 坑井 pt-weighted RMSE）
  - ens 組合せ × OK レシピ（strict w / 外挿のみ 0.3）ブレンド
比較基準: 現ベスト = k+ln+i+i43 + OK 0.7/0.3 = 11.67（o_gp/validate_gp）

実行: cd p_field_reflux && uv run python blend_eval.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
I_DIR = HERE.parent / "i_transformer_offset"
L_DIR = HERE.parent / "l_transformer_onewindow"
O_DIR = HERE.parent / "o_gp"

zk = np.load(K_DIR / "carry_dump.npz")
zi = np.load(I_DIR / "carry_dump.npz")
zi43 = np.load(I_DIR / "carry_dump_s43.npz")
zln = np.load(L_DIR / "carry_dump_noaug.npz")
zp = np.load(HERE / "carry_dump.npz")
zgp = np.load(O_DIR / "gp_dump.npz")
wids = sorted({k.rsplit("_", 1)[0] for k in zk.files if k.endswith("_pred")})

MODELS = {
    "p":            lambda w: zp[f"{w}_pred"].astype(np.float64),
    "k":            lambda w: zk[f"{w}_pred"].astype(np.float64),
    "k+ln+i+i43":   lambda w: (zk[f"{w}_pred"] + zln[f"{w}_pred"] + zi[f"{w}_pred"]
                               + zi43[f"{w}_pred"]).astype(np.float64) / 4.0,
    "p+ln+i+i43":   lambda w: (zp[f"{w}_pred"] + zln[f"{w}_pred"] + zi[f"{w}_pred"]
                               + zi43[f"{w}_pred"]).astype(np.float64) / 4.0,
    "p+k+ln+i+i43": lambda w: (zp[f"{w}_pred"] + zk[f"{w}_pred"] + zln[f"{w}_pred"]
                               + zi[f"{w}_pred"] + zi43[f"{w}_pred"]).astype(np.float64) / 5.0,
    "p+k":          lambda w: (zp[f"{w}_pred"] + zk[f"{w}_pred"]).astype(np.float64) / 2.0,
    "p+k+ln":       lambda w: (zp[f"{w}_pred"] + zk[f"{w}_pred"]
                               + zln[f"{w}_pred"]).astype(np.float64) / 3.0,
}


def evaluate(fn, w_strict=None, w_ext=0.3):
    """fn=モデル予測。w_strict 指定時は OK レシピブレンド込み。"""
    se = n = 0.0
    for wid in wids:
        gt = zk[f"{wid}_true"].astype(np.float64)
        ps = int(zk[f"{wid}_meta"][0])
        valid = ~np.isnan(gt)
        valid[:ps] = False
        if not valid.any():
            continue
        pr = fn(wid).copy()
        if w_strict is not None:
            s = zgp[f"{wid}_oks"].astype(np.float64)
            e = zgp[f"{wid}_oke"].astype(np.float64)
            ms = ~np.isnan(s)
            me = np.isnan(s) & ~np.isnan(e)
            pr[ms] = (1 - w_strict) * pr[ms] + w_strict * s[ms]
            pr[me] = (1 - w_ext) * pr[me] + w_ext * e[me]
        d = pr[valid] - gt[valid]
        se += float(np.sum(d * d)); n += int(valid.sum())
    return math.sqrt(se / n)


def main():
    print(f"val wells={len(wids)}   (参考: 現ベスト k+ln+i+i43 + OK0.7/0.3 = 11.67)\n")
    print(f"{'model':>14} | 単体   | +OK w=0.5 | w=0.6 | w=0.7 | w=0.8")
    print("-" * 66)
    for name, fn in MODELS.items():
        solo = evaluate(fn)
        row = [evaluate(fn, w_strict=w) for w in (0.5, 0.6, 0.7, 0.8)]
        print(f"{name:>14} | {solo:6.2f} | " + " | ".join(f"{r:5.2f}" for r in row))


if __name__ == "__main__":
    main()
