"""make_field_dump.py — 全 773 坑井の OK kriging field を事前計算（ch16/17 用）

リーク回避:
  - train 坑井（619）: pool = train から **自坑井を除外**（leave-one-out）。
    近傍の dip は本番でも既知（全て train 坑井）なので self 除外だけで十分。
  - val 坑井（154）: pool = train 619 全部（本番 test と同じ構図）。

出力: field_dump.npz  {wid}_oke = OK 事後平均（ext, du0=300 減重, 候補ゼロは全 NaN）
                      {wid}_sig = 事後 σ[ft]
※ test 用は build_nb 時に pool=全 773 で同じ関数を呼べばよい。

実行: cd p_field_reflux && uv run python make_field_dump.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
M_DIR = HERE.parent / "m_kriging"
O_DIR = HERE.parent / "o_gp"
sys.path.insert(0, str(K_DIR))
sys.path.insert(0, str(M_DIR))
sys.path.insert(0, str(O_DIR))
from dataset import preload_wells                                  # noqa: E402
from validate_kriging import candidates, project_candidates       # noqa: E402
from gp_field import load_params, ok_predict                       # noqa: E402

DU0_EXT = 300.0


def field_for(w, pool, pc, paz, pids, params, exclude_wid=None):
    """1 坑井の OK field（事後平均 ext・σ）。候補ゼロなら (None, None)。"""
    idx, _d, ca, sa = candidates(w, pool, pc, paz, pids)
    if exclude_wid is not None:
        idx = np.array([j for j in idx if pids[j] != exclude_wid], dtype=int)
    if len(idx) == 0:
        return None, None
    F, DV, DU = project_candidates(w, pool, pids, idx, ca, sa)
    if F is None:
        return None, None
    ut = w.X * ca + w.Y * sa
    u_rel = np.abs(ut - float(ut[w.ps - 1]))
    dip_a = float(w.dip[w.ps - 1]) if not np.isnan(w.dip[w.ps - 1]) else 0.0
    mean, var, _ = ok_predict(F, DV, DU, u_rel, params, du0=DU0_EXT)
    return (mean + dip_a).astype(np.float32), np.sqrt(var).astype(np.float32)


def main():
    split = json.loads((K_DIR / "val_wells.json").read_text())
    params = load_params(O_DIR / "variogram.json")
    print("loading wells ...")
    pool = preload_wells(split["train"], "train")
    val_store = preload_wells(split["val"], "train")
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    dump, n_cov = {}, 0
    jobs = [(wid, pool[wid], wid) for wid in pids] \
        + [(wid, val_store[wid], None) for wid in val_store]
    for i, (wid, w, excl) in enumerate(jobs):
        oke, sig = field_for(w, pool, pc, paz, pids, params, exclude_wid=excl)
        if oke is None:
            oke = np.full(w.n, np.nan, dtype=np.float32)
            sig = np.full(w.n, np.nan, dtype=np.float32)
        else:
            n_cov += 1
        dump[f"{wid}_oke"] = oke
        dump[f"{wid}_sig"] = sig
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(jobs)} wells")

    np.savez_compressed(HERE / "field_dump.npz", **dump)
    print(f"covered {n_cov}/{len(jobs)} wells  ->  {HERE / 'field_dump.npz'}")


if __name__ == "__main__":
    main()
