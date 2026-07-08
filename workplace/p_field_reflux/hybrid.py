"""hybrid.py — 三分割 hybrid の正式実装（採用構成, val 11.40ft）

blend_eval.py の探索で見つけた採用構成を、提出パイプライン（build_nb）からも使える
純関数として切り出したもの。点を OK field のカバレッジで 3 セグメントに分け、
それぞれ最強の予測器を割り当てる:

  strict 点   （~isnan(oks), 点の ~86%）: w_strict·oks + (1-w_strict)·ens5
  外挿のみ点  （isnan(oks) & ~isnan(oke), ~3%）: p 単独
              （p は field を入力チャネルで内在化済み → oke を出力側で混ぜると悪化）
  候補ゼロ点  （両方 NaN, ~11%）: ens4 = (k+ln+i+i43)/4
              （p は field 依存で carry 力が低下するため外す）

ens5 = (p+k+ln+i+i43)/5, w_strict=0.7。根拠は README / blend_eval.py。

実行（val 154 坑井の検証 = スモークテスト）:
  cd p_field_reflux && uv run python hybrid.py
期待値: overall 11.40ft（2026-07-07 記録）
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

W_STRICT = 0.7


def three_way_hybrid(oks: np.ndarray, oke: np.ndarray,
                     ens5: np.ndarray, p: np.ndarray, ens4: np.ndarray,
                     w_strict: float = W_STRICT) -> np.ndarray:
    """1 坑井分の三分割 hybrid 予測を返す（全配列は同長, dip_resid スケール）。

    oks/oke: OK field の strict / ext 事後平均（field dump の {wid}_oks/_oke）。
    ens5/p/ens4: モデル側予測。NaN セグメント判定は oks/oke のみで行う。
    """
    oks = oks.astype(np.float64)
    oke = oke.astype(np.float64)
    ms = ~np.isnan(oks)                     # strict カバー
    me = np.isnan(oks) & ~np.isnan(oke)     # 外挿のみ
    out = ens4.astype(np.float64).copy()    # 既定 = 候補ゼロ
    out[ms] = w_strict * oks[ms] + (1.0 - w_strict) * ens5[ms]
    out[me] = p[me]
    return out


# ---------------------------------------------------------------------------
# val 154 坑井での検証（スモークテスト）。dump 済み npz のみ使用・数秒。
# ---------------------------------------------------------------------------
def main():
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

    seg_se = {"strict": [0.0, 0], "ext-only": [0.0, 0], "zero-cand": [0.0, 0]}
    se = n = 0.0
    for wid in wids:
        gt = zk[f"{wid}_true"].astype(np.float64)
        ps = int(zk[f"{wid}_meta"][0])
        valid = ~np.isnan(gt)
        valid[:ps] = False
        if not valid.any():
            continue
        preds = [z[f"{wid}_pred"].astype(np.float64) for z in (zp, zk, zln, zi, zi43)]
        ens5 = sum(preds) / 5.0
        ens4 = sum(preds[1:]) / 4.0
        oks, oke = zgp[f"{wid}_oks"], zgp[f"{wid}_oke"]
        pr = three_way_hybrid(oks, oke, ens5, preds[0], ens4)

        d = pr[valid] - gt[valid]
        se += float(np.sum(d * d)); n += int(valid.sum())
        ms = ~np.isnan(oks.astype(np.float64))
        me = np.isnan(oks.astype(np.float64)) & ~np.isnan(oke.astype(np.float64))
        for key, m in (("strict", ms), ("ext-only", me), ("zero-cand", ~ms & ~me)):
            mm = valid & m
            if mm.any():
                dd = pr[mm] - gt[mm]
                seg_se[key][0] += float(np.sum(dd * dd))
                seg_se[key][1] += int(mm.sum())

    print(f"val wells={len(wids)}, pts={int(n)}")
    print(f"three-way hybrid overall RMSE: {math.sqrt(se / n):.2f} ft   (期待値 11.40)")
    for key, (s, k) in seg_se.items():
        pct = 100.0 * k / n
        print(f"  {key:>9}: {math.sqrt(s / k):6.2f} ft  ({k} pts, {pct:.1f}%)")


if __name__ == "__main__":
    main()
