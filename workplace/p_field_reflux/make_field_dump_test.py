"""make_field_dump_test.py — test 坑井の OK kriging field を事前計算（提出パイプライン用）

train/val 用の make_field_dump.py と対。test 坑井（ローカル = サンプル 3 坑井、
Kaggle 本番 = 隠し test）に対し **pool = 全 773 train 坑井**（train 619 + val 154）で
OK field を計算する。test は XY 全区間既知・アンカー dip は TVT_input 由来の
known_dip_resid[ps-1] で取れるため、train 側と同じ手順がそのまま成立する。

出力: field_dump_test.npz
  {wid}_oks = OK 事後平均 strict（du0=None。外挿サンプル実質除外・非カバー点 NaN）
              → 三分割 hybrid の strict ブレンド用（0.7·oks + 0.3·ens5）
  {wid}_oke = OK 事後平均 ext（du0=300 減重。候補ゼロ坑井は全 NaN）
              → p_ モデルの ch16 入力（attach_field 互換キー）
  {wid}_sig = ext の事後 σ[ft] → p_ モデルの ch17 入力 exp(-σ/10)
セグメント判定は NaN パターンから導出:
  strict = ~isnan(oks) / 外挿のみ = isnan(oks)&~isnan(oke) / 候補ゼロ = 全 NaN。

リーク方針: 本番 test は train と重複しないので **自己除外なし**が正しい構図。
ローカルのサンプル 3 坑井は train 由来の複製のため、そのまま計算すると自坑井
（dv=0）が pool に混ざり過度に楽観的になる。ローカルの精度検証には --loo
（well_id 一致する pool 坑井を除外）を使うこと。既定は本番と同じ挙動。

実行: cd p_field_reflux && uv run python make_field_dump_test.py [--loo] [--smoke]
  --smoke: pool を先頭 60 坑井に絞った動作確認（出力は field_dump_test_smoke.npz）
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K_DIR = HERE.parent / "k_offset_attention"
M_DIR = HERE.parent / "m_kriging"
O_DIR = HERE.parent / "o_gp"
sys.path.insert(0, str(K_DIR))
sys.path.insert(0, str(M_DIR))
sys.path.insert(0, str(O_DIR))
from dataset import FEAT_ROOT, preload_wells                       # noqa: E402
from validate_kriging import candidates, project_candidates       # noqa: E402
from gp_field import load_params, ok_predict                       # noqa: E402

DU0_EXT = 300.0      # make_field_dump.py / o_gp/validate_gp.py と同一値


def field_for_test(w, pool, pc, paz, pids, params, exclude_wid=None):
    """1 坑井の OK field。返り値 (oks, oke, sig)。候補ゼロなら None。"""
    idx, _d, ca, sa = candidates(w, pool, pc, paz, pids)
    if exclude_wid is not None:
        idx = np.array([j for j in idx if pids[j] != exclude_wid], dtype=int)
    if len(idx) == 0:
        return None
    F, DV, DU = project_candidates(w, pool, pids, idx, ca, sa)
    if F is None:
        return None
    ut = w.X * ca + w.Y * sa
    u_rel = np.abs(ut - float(ut[w.ps - 1]))
    dip_a = float(w.dip[w.ps - 1]) if not np.isnan(w.dip[w.ps - 1]) else 0.0
    ms, _vs, _ = ok_predict(F, DV, DU, u_rel, params, du0=None)       # strict
    me, ve, _ = ok_predict(F, DV, DU, u_rel, params, du0=DU0_EXT)     # ext
    return ((ms + dip_a).astype(np.float32),
            (me + dip_a).astype(np.float32),
            np.sqrt(ve).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loo", action="store_true",
                    help="pool から同 well_id を除外（ローカルのサンプル test 検証用）")
    ap.add_argument("--smoke", action="store_true",
                    help="pool 60 坑井のみの動作確認（出力ファイル名も分ける）")
    args = ap.parse_args()

    split = json.loads((K_DIR / "val_wells.json").read_text())
    params = load_params(O_DIR / "variogram.json")
    pool_ids = split["train"] + split["val"]          # 全 773
    if args.smoke:
        pool_ids = pool_ids[:60]
    test_ids = sorted(p.stem.split("__")[0]
                      for p in (FEAT_ROOT / "test" / "horizontal").glob("*__horizontal.csv"))
    print(f"pool={len(pool_ids)} wells, test={len(test_ids)} wells "
          f"(loo={args.loo}, smoke={args.smoke})")

    t0 = time.time()
    pool = preload_wells(pool_ids, "train")
    print(f"pool loaded in {time.time() - t0:.0f}s")
    store = preload_wells(test_ids, "test", is_test=True)
    pids = list(pool)
    pc = np.array([[float(pool[p].X.mean()), float(pool[p].Y.mean())] for p in pids])
    paz = np.array([math.atan2(float(pool[p].Y[-1] - pool[p].Y[0]),
                               float(pool[p].X[-1] - pool[p].X[0])) for p in pids])

    dup = [wid for wid in store if wid in pool]
    if dup and not args.loo:
        print(f"[warn] test と pool で well_id 重複 {dup} — サンプル test の自己リーク。"
              f"精度検証には --loo を使うこと（本番 Kaggle では起こらない）")

    dump, n_cov = {}, 0
    t0 = time.time()
    for i, (wid, w) in enumerate(store.items()):
        res = field_for_test(w, pool, pc, paz, pids, params,
                             exclude_wid=wid if args.loo else None)
        if res is None:
            oks = oke = sig = np.full(w.n, np.nan, dtype=np.float32)
        else:
            oks, oke, sig = res
            n_cov += 1
        dump[f"{wid}_oks"] = oks
        dump[f"{wid}_oke"] = oke
        dump[f"{wid}_sig"] = sig
        n_s = int((~np.isnan(oks[w.ps:])).sum())
        n_e = int((np.isnan(oks[w.ps:]) & ~np.isnan(oke[w.ps:])).sum())
        n_p = w.n - w.ps
        print(f"  {wid}: pred {n_p} pts -> strict {n_s} ({100 * n_s / n_p:.0f}%), "
              f"ext-only {n_e}, none {n_p - n_s - n_e}")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(store)} wells ({time.time() - t0:.0f}s)")

    suffix = "_smoke" if args.smoke else "_loo" if args.loo else ""
    out = HERE / f"field_dump_test{suffix}.npz"
    np.savez_compressed(out, **dump)
    print(f"covered {n_cov}/{len(store)} wells in {time.time() - t0:.0f}s  ->  {out}")


if __name__ == "__main__":
    main()
