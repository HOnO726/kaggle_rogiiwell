"""ensemble_eval.py — 種違いアンサンブル ＋ TTA(複数 known_len 平均) を val で評価

計算資源(notebook 90分, 実測2分)を活かす方向。以下を全 val で比較:
  - 単体(best_model.pt)                     : 現状
  - ensemble(種違いモデルの dip 平均)        : 王道の安定改善
  - ensemble + TTA(known_len 複数平均)       : 推論多様化
  - 各々に距離 tier offset ブレンドを重ねる

全て offset プール=train のみ(val→val リーク無し)。最良構成を submission notebook に反映する。

実行(アンサンブル学習完了後): cd i_transformer_offset && uv run python ensemble_eval.py
"""
from __future__ import annotations

import json
import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from dataset import preload_wells, compute_offset_features
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
VAL_SPLIT = HERE / "val_wells.json"
TTA_KNOWN = [128, 192, 256, 320, 384]   # TTA: carry の既知文脈長を変えて平均


def cfg_from_ckpt(d):
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


@torch.no_grad()
def carry_once(model, w, cfg, stats, device, amp, known_len):
    """known_len を指定して carry。埋めた dip[ps:n] を返す(非破壊)。"""
    saved_kl = cfg.val_known_len
    cfg.val_known_len = known_len
    true_dip = w.dip.copy(); work = true_dip.copy(); work[w.ps:] = np.nan
    saved = w.dip; w.dip = work
    try:
        autoreg_fill(model, w, cfg, stats, device, amp)
        seg = w.dip[w.ps:w.n].copy()
    finally:
        w.dip = saved; cfg.val_known_len = saved_kl
    return seg


def w_tier(d):
    return 0.8 if d < 300 else 0.6 if d < 600 else 0.4 if d < 1000 else 0.2


def rmse_over(preds, store, eval_ids):
    """preds[wid] = dip[ps:n] 予測. pt-weighted RMSE(ft)."""
    se = n = 0.0
    for wid in eval_ids:
        w = store[wid]
        gt = w.dip[w.ps:w.n]  # 注: ここでは w.dip は真値(未マスク)
        valid = ~np.isnan(gt)
        d = preds[wid][valid] - gt[valid]
        se += float(np.sum(d * d)); n += int(valid.sum())
    return math.sqrt(se / n)


def blend(preds, store, eval_ids):
    """各予測に距離 tier offset ブレンドを重ねた予測を返す。"""
    out = {}
    for wid in eval_ids:
        w = store[wid]; ps, n = w.ps, w.n
        pr = preds[wid].copy()
        if float(w.off_cov) > 0.5:
            off_anch = (w.off_dip - w.off_dip[ps - 1] + w.dip[ps - 1])[ps:n]
            wt = w_tier(float(w.off_dist))
            pr = (1 - wt) * pr + wt * off_anch
        out[wid] = pr
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads(VAL_SPLIT.read_text())
    store = preload_wells(split["val"], "train")
    eval_ids = [w for w in sorted(store) if store[w].n - store[w].ps >= 1]
    pool = preload_wells(split["train"], "train")
    compute_offset_features(store, pool, exclude_self=False)

    # 存在するモデルを収集
    ckpts = [HERE / "best_model.pt"] + sorted(HERE.glob("best_model_s*.pt"))
    ckpts = [c for c in ckpts if c.exists()]
    print(f"models: {[c.name for c in ckpts]}\nval={len(eval_ids)}\n")

    # 各モデル × (単一 known_len=256) と (TTA 平均) の carry を計算
    per_model_single = []   # list of dict wid->dip
    per_model_tta = []
    for c in ckpts:
        ck = torch.load(c, map_location=device)
        cfg = cfg_from_ckpt(ck["cfg"]); stats = ck["stats"]
        amp = torch.bfloat16 if device.type == "cuda" else None
        m = build_model(cfg, device); m.load_state_dict(ck["model"]); m.eval()
        single, tta = {}, {}
        for wid in eval_ids:
            w = store[wid]
            single[wid] = carry_once(m, w, cfg, stats, device, amp, 256)
            passes = [carry_once(m, w, cfg, stats, device, amp, kl) for kl in TTA_KNOWN]
            tta[wid] = np.mean(np.stack(passes), axis=0)
        per_model_single.append(single); per_model_tta.append(tta)
        print(f"  {c.name}: done")

    def avg_models(lst, k):
        return {wid: np.mean(np.stack([d[wid] for d in lst[:k]]), axis=0) for wid in eval_ids}

    print(f"\n{'config':>34} {'pt-weighted RMSE':>18}")
    # 単体(s42)
    print(f"{'single (s42, kl256)':>34} {rmse_over(per_model_single[0], store, eval_ids):18.2f}")
    print(f"{'single (s42) + blend':>34} {rmse_over(blend(per_model_single[0], store, eval_ids), store, eval_ids):18.2f}")
    # アンサンブル(1..N)
    for k in range(2, len(ckpts) + 1):
        ens = avg_models(per_model_single, k)
        print(f"{f'ensemble x{k} (kl256)':>34} {rmse_over(ens, store, eval_ids):18.2f}")
        print(f"{f'ensemble x{k} + blend':>34} {rmse_over(blend(ens, store, eval_ids), store, eval_ids):18.2f}")
    # 全モデル TTA アンサンブル
    ens_tta = avg_models(per_model_tta, len(ckpts))
    print(f"{f'ensemble x{len(ckpts)} + TTA':>34} {rmse_over(ens_tta, store, eval_ids):18.2f}")
    print(f"{f'ensemble x{len(ckpts)} + TTA + blend':>34} {rmse_over(blend(ens_tta, store, eval_ids), store, eval_ids):18.2f}")
    print("\n(参考) i_ 単体+blend=13.78, f_=17.72")


if __name__ == "__main__":
    main()
