"""blend_field_model.py — dip 場（kriging wmean）× モデル carry の点ごとブレンド評価

validate_kriging の結論（wmean LV=200, covered 10.56ft / 86.4%）を受けて、
k_/i_ の carry ダンプと組み合わせ、提出構成の候補を GPU なしで探索する。

構成:
  - model = k_ 単体 / k+i+i43 アンサンブル（現行ベスト 13.39 のベース）
  - field = wmean LV=200（カバー外は NaN → model にフォールバック）
  - blend: covered 点のみ pred = (1-w)·model + w·field, w ∈ grid
  - 参考: field を「2つ目のモデル」として単純平均も

実行: cd m_kriging && uv run python blend_field_model.py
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
sys.path.insert(0, str(K_DIR))
sys.path.insert(0, str(HERE))
from dataset import preload_wells  # noqa: E402
from validate_kriging import candidates, project_candidates, predict  # noqa: E402

LV = 200.0
EST = "wmean"


def load_dump(path):
    z = np.load(path)
    return z


def main():
    split = json.loads((K_DIR / "val_wells.json").read_text())
    zk = load_dump(K_DIR / "carry_dump.npz")
    zi = load_dump(I_DIR / "carry_dump.npz")
    zi43 = load_dump(I_DIR / "carry_dump_s43.npz")
    zl = load_dump(HERE.parent / "l_transformer_onewindow" / "carry_dump.npz")
    wids = sorted({k.rsplit("_", 1)[0] for k in zk.files})

    print("loading wells for field prediction ...")
    pool = preload_wells(split["train"], "train")
    store = preload_wells(split["val"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    # ---- 各坑井の field 予測（アンカー整列済み・非カバー点 NaN）を先に計算 ----
    field = {}
    for wid in wids:
        w = store[wid]
        ps = w.ps
        dip_a = float(w.dip[ps - 1]) if not np.isnan(w.dip[ps - 1]) else 0.0
        idx, d, ca, sa = candidates(w, pool, pc, paz, pids)
        F, DV = (project_candidates(w, pool, pids, idx, ca, sa)
                 if len(idx) else (None, None))
        if F is None:
            field[wid] = np.full(w.n, np.nan)
        else:
            field[wid] = predict(F, DV, LV, EST) + dip_a
    n_cov = sum(1 for wid in wids if not np.all(np.isnan(field[wid])))
    print(f"field covered wells: {n_cov}/{len(wids)}")

    models = {
        "k_": lambda wid: zk[f"{wid}_pred"],
        "l_": lambda wid: zl[f"{wid}_pred"],
        "k+l": lambda wid: (zk[f"{wid}_pred"] + zl[f"{wid}_pred"]) / 2.0,
        "k+i+i43": lambda wid: (zk[f"{wid}_pred"] + zi[f"{wid}_pred"]
                                + zi43[f"{wid}_pred"]) / 3.0,
        "k+l+i": lambda wid: (zk[f"{wid}_pred"] + zl[f"{wid}_pred"]
                              + zi[f"{wid}_pred"]) / 3.0,
        "k+l+i+i43": lambda wid: (zk[f"{wid}_pred"] + zl[f"{wid}_pred"]
                                  + zi[f"{wid}_pred"] + zi43[f"{wid}_pred"]) / 4.0,
        "2k+2l+i+i43": lambda wid: (2 * zk[f"{wid}_pred"] + 2 * zl[f"{wid}_pred"]
                                    + zi[f"{wid}_pred"] + zi43[f"{wid}_pred"]) / 6.0,
    }

    def evaluate(fn):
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

    W_GRID = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]
    print(f"\n{'model base':>10} | " + " ".join(f"w={w:>4}" for w in W_GRID)
          + "   (w=field の重み, 非カバー点は model)")
    print("-" * 80)
    for mname, mfn in models.items():
        row = []
        for wgt in W_GRID:
            def fn(wid, mfn=mfn, wgt=wgt):
                pr = mfn(wid).astype(np.float64).copy()
                f = field[wid]
                m = ~np.isnan(f)
                pr[m] = (1 - wgt) * pr[m] + wgt * f[m]
                return pr
            row.append(evaluate(fn))
        print(f"{mname:>10} | " + " ".join(f"{r:6.2f}" for r in row))
    print("\n(参考) 現行提出構成 k+i+i43+tier×0.5 = 13.39 / モデル tf 天井 = 9.64")


if __name__ == "__main__":
    main()
