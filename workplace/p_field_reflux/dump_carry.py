"""dump_carry.py — 全 val 坑井の carry 予測 dip を npz に保存（アンサンブル素材）

i_ と k_ で同じスクリプトを使い、各フォルダの best_model.pt / train.py / dataset.py で
carry 推論した dip 配列を carry_dump.npz に書き出す。モジュール名が衝突するため
（両フォルダとも dataset/train）、プロセスを分けて実行し npz で受け渡す。

実行: 各フォルダで  uv run python dump_carry.py
保存: carry_dump.npz  {wid}_pred / {wid}_true / {wid}_meta=[ps, off_cov, off_dist]
"""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from dataset import preload_wells, compute_offset_features, attach_field
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
import sys
CKPT_PATH = HERE / (sys.argv[1] if len(sys.argv) > 1 else "best_model.pt")
VAL_SPLIT = HERE / "val_wells.json"
OUT = HERE / (sys.argv[2] if len(sys.argv) > 2 else "carry_dump.npz")


def cfg_from_ckpt(d):
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = cfg_from_ckpt(ckpt["cfg"]); stats = ckpt["stats"]
    amp = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    model = build_model(cfg, device); model.load_state_dict(ckpt["model"]); model.eval()
    print(f"loaded {CKPT_PATH} (val_rmse={ckpt.get('val_rmse'):.2f}ft)")

    split = json.loads(VAL_SPLIT.read_text())
    store = preload_wells(split["val"], "train")
    eval_ids = [w for w in sorted(store) if store[w].n - store[w].ps >= 1]
    pool = preload_wells(split["train"], "train")
    cov = compute_offset_features(store, pool, exclude_self=False)
    f_cov = attach_field(store, HERE / "field_dump.npz")
    print(f"val={len(eval_ids)}  offset cov={cov}  field cov={f_cov}")

    out = {}
    for vid in eval_ids:
        w = store[vid]
        true_dip = w.dip.copy()
        work = true_dip.copy(); work[w.ps:] = np.nan
        saved = w.dip; w.dip = work
        try:
            autoreg_fill(model, w, cfg, stats, device, amp)
            out[f"{vid}_pred"] = w.dip.copy()
        finally:
            w.dip = saved
        out[f"{vid}_true"] = true_dip
        out[f"{vid}_meta"] = np.array([w.ps, float(w.off_cov), float(w.off_dist)],
                                      dtype=np.float64)
        # ブレンド用に転写 dip も保存（i_/k_ で同一のはずだが各自保存して検証可能に）
        out[f"{vid}_offdip"] = w.off_dip.copy()
    np.savez_compressed(OUT, **out)
    print(f"saved {len(eval_ids)} wells -> {OUT}")


if __name__ == "__main__":
    main()
