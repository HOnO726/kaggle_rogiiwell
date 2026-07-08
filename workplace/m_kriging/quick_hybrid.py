"""quick_hybrid.py — 厳密カバー点(w=0.7固定) + 外挿のみ点(小重み) の二段ブレンド検証

v2 の教訓: 端部外挿点(+2.7%)を厳密カバー点と同じ重みで混ぜると全体が悪化する。
そこで field を 2 回計算する:
  strict = lu→0 相当（u 範囲内の坑井のみ寄与。v1 と同一 = 12.04 の構成）
  ext    = lu=150 の外挿込み
strict が NaN で ext が有効な点（外挿でしか埋まらない点）にだけ w_ext を試す。

実行: cd m_kriging && uv run python quick_hybrid.py
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
I_DIR = HERE.parent / "i_transformer_offset"
sys.path.insert(0, str(K_DIR)); sys.path.insert(0, str(HERE))
from dataset import preload_wells  # noqa: E402
from validate_kriging import candidates, project_candidates, predict  # noqa: E402

L_DIR = HERE.parent / "l_transformer_onewindow"
split = json.loads((K_DIR / "val_wells.json").read_text())
zk = np.load(K_DIR / "carry_dump.npz")
zi = np.load(I_DIR / "carry_dump.npz")
zi43 = np.load(I_DIR / "carry_dump_s43.npz")
zl = np.load(L_DIR / "carry_dump.npz")
zln = np.load(L_DIR / "carry_dump_noaug.npz")
wids = sorted({k.rsplit("_", 1)[0] for k in zk.files})

print("loading wells ...")
pool = preload_wells(split["train"], "train")
store = preload_wells(split["val"], "train")
pids = list(pool)
pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                           float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

strict, ext = {}, {}
for wid in wids:
    w = store[wid]
    ps = w.ps
    dip_a = float(w.dip[ps - 1]) if not np.isnan(w.dip[ps - 1]) else 0.0
    idx, d, ca, sa = candidates(w, pool, pc, paz, pids)
    F, DV, DU = (project_candidates(w, pool, pids, idx, ca, sa)
                 if len(idx) else (None, None, None))
    if F is None:
        strict[wid] = ext[wid] = np.full(w.n, np.nan)
        continue
    ps_, _ = predict(F, DV, DU, 200.0, "wmean", lu=1e-6)   # 厳密(範囲内のみ)
    pe_, _ = predict(F, DV, DU, 200.0, "wmean", lu=150.0)  # 外挿込み
    strict[wid] = ps_ + dip_a
    ext[wid] = pe_ + dip_a

MODELS = {
    "k+i+i43":       lambda wid: (zk[f"{wid}_pred"] + zi[f"{wid}_pred"]
                                  + zi43[f"{wid}_pred"]) / 3.0,
    "k+l+i+i43":     lambda wid: (zk[f"{wid}_pred"] + zl[f"{wid}_pred"]
                                  + zi[f"{wid}_pred"] + zi43[f"{wid}_pred"]) / 4.0,
    "k+ln+i+i43":    lambda wid: (zk[f"{wid}_pred"] + zln[f"{wid}_pred"]
                                  + zi[f"{wid}_pred"] + zi43[f"{wid}_pred"]) / 4.0,
    "k+l+ln+i+i43":  lambda wid: (zk[f"{wid}_pred"] + zl[f"{wid}_pred"] + zln[f"{wid}_pred"]
                                  + zi[f"{wid}_pred"] + zi43[f"{wid}_pred"]) / 5.0,
    "l+ln+k":        lambda wid: (zl[f"{wid}_pred"] + zln[f"{wid}_pred"]
                                  + zk[f"{wid}_pred"]) / 3.0,
    "l+ln+k+i":      lambda wid: (zl[f"{wid}_pred"] + zln[f"{wid}_pred"]
                                  + zk[f"{wid}_pred"] + zi[f"{wid}_pred"]) / 4.0,
}

def evaluate(model, w_ext):
    se = n = 0.0
    for wid in wids:
        true = zk[f"{wid}_true"]; ps = int(zk[f"{wid}_meta"][0])
        pr = model(wid).astype(np.float64).copy()
        s, e = strict[wid], ext[wid]
        ms = ~np.isnan(s)
        me = np.isnan(s) & ~np.isnan(e)     # 外挿でしか埋まらない点
        pr[ms] = 0.3 * pr[ms] + 0.7 * s[ms]
        if w_ext > 0:
            pr[me] = (1 - w_ext) * pr[me] + w_ext * e[me]
        gt = true[ps:]; valid = ~np.isnan(gt)
        d_ = pr[ps:][valid] - gt[valid]
        se += float(np.sum(d_ * d_)); n += int(valid.sum())
    return math.sqrt(se / n)

W_EXT = (0.0, 0.3)
print(f"{'base':>14} | " + " ".join(f"w_ext={w}" for w in W_EXT))
for name, m in MODELS.items():
    print(f"{name:>14} | " + "   ".join(f"{evaluate(m, w):6.2f}" for w in W_EXT))
print("\n(参考) 現ベスト: k+i+i43, w_ext=0.3 → 11.91")
