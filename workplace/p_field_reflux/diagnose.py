"""diagnose.py — train/val ギャップの内訳を分離する診断スクリプト（k_offset_attention 版）

i_ の diagnose.py を offset memory 対応にしたもの。best_model.pt をそのまま使い、
全 val 坑井に対して 2 通りの RMSE を測る:

  - val_tf      : teacher forcing・1 窓（真の dip 文脈を与える）での予測区間 RMSE。
                  「未知坑井への純粋な汎化性能」。
  - val_autoreg : 本番と同形の自己回帰 carry 推論での予測区間 RMSE（全 val 坑井）。
                  val_tf との差 = carry の誤差累積（exposure bias）の寄与。

追加: offset 有無別の内訳（README の必須チェック — offset 無し坑井が i_ と同等か）。

実行:
  cd k_offset_attention && uv run python diagnose.py
  uv run python diagnose.py --limit 60   # 動作確認（val 坑井を制限）
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from dataset import DIP_SCALE, build_window, build_offset_memory, preload_wells
from train import Config, build_model, autoreg_fill

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "best_model.pt"
VAL_SPLIT_PATH = HERE / "val_wells.json"


def cfg_from_ckpt(d: dict) -> Config:
    """checkpoint に保存された cfg dict から Config を復元（未知キーは無視）。"""
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known})


@torch.no_grad()
def evaluate_teacher_forcing(model, store, stats, cfg, device, amp_dtype, well_ids):
    """val を train と同じ 1 窓 teacher forcing で評価（誤差累積なし）。"""
    model.eval()
    se = n = 0.0
    per_well = []
    for wid in well_ids:
        w = store[wid]
        if w.ps < cfg.min_known or w.n - w.ps < cfg.min_pred:
            continue
        a = w.ps - 1
        known_len = min(w.ps, cfg.val_known_len)
        s = a - known_len + 1
        pred_len = min(w.n - (a + 1), cfg.L - known_len)
        e = a + 1 + pred_len
        feat, twf, target, loss_mask = build_window(w, s, e, a, stats, cfg.tw_max)
        offm = build_offset_memory(w, s, e, a)
        horiz = torch.from_numpy(feat).unsqueeze(0).to(device)
        tw = torch.from_numpy(twf).unsqueeze(0).to(device)
        off = torch.from_numpy(offm).unsqueeze(0).to(device)
        hpad = torch.zeros(1, feat.shape[0], dtype=torch.bool, device=device)
        tpad = torch.zeros(1, twf.shape[0], dtype=torch.bool, device=device)
        opad = torch.zeros(1, offm.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(horiz, tw, off, hpad, tpad, opad).float().cpu().numpy()[0]
        m = loss_mask > 0.5
        if not m.any():
            continue
        d = (pred[m] - target[m]) * DIP_SCALE
        se += float(np.sum(d * d)); n += int(m.sum())
        per_well.append((wid, math.sqrt(float(np.mean(d * d))), int(m.sum())))
    rmse = math.sqrt(se / n) if n else float("nan")
    return rmse, per_well


@torch.no_grad()
def evaluate_autoreg_perwell(model, store, stats, cfg, device, amp_dtype, well_ids):
    """全 val 坑井で自己回帰 carry の RMSE(ft) を返す（per-well 付き）。"""
    model.eval()
    se = n = base_se = 0.0
    per_well = []
    for wid in well_ids:
        w = store[wid]
        if w.n - w.ps < 1:
            continue
        true_dip = w.dip.copy()
        work = true_dip.copy()
        work[w.ps:] = np.nan
        saved = w.dip
        w.dip = work
        try:
            autoreg_fill(model, w, cfg, stats, device, amp_dtype)
            pr = w.dip[w.ps:w.n]; gt = true_dip[w.ps:w.n]
            valid = ~np.isnan(gt)
            if not valid.any():
                continue
            d = pr[valid] - gt[valid]
            se += float(np.sum(d * d)); n += int(valid.sum())
            dip_a0 = float(true_dip[w.ps - 1]) if not np.isnan(true_dip[w.ps - 1]) else 0.0
            bd = dip_a0 - gt[valid]
            base_se += float(np.sum(bd * bd))
            per_well.append((wid, math.sqrt(float(np.mean(d * d))), int(valid.sum())))
        finally:
            w.dip = saved
    rmse = math.sqrt(se / n) if n else float("nan")
    base = math.sqrt(base_se / n) if n else float("nan")
    return rmse, base, per_well


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def pt_weighted(per_well, wids=None):
    """per-well (wid, rmse, n) を点数加重 RMSE に集計。wids で坑井を絞れる。"""
    rows = [r for r in per_well if wids is None or r[0] in wids]
    if not rows:
        return float("nan"), 0
    se = sum(r * r * np_ for _, r, np_ in rows)
    n = sum(np_ for _, _, np_ in rows)
    return math.sqrt(se / n), len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="val 坑井数を制限")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = cfg_from_ckpt(ckpt["cfg"])
    stats = ckpt["stats"]
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    print(f"device={device}  amp={amp_dtype}")
    print(f"ckpt best val_rmse(48 wells, autoreg)={ckpt.get('val_rmse'):.2f}ft")

    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    split = json.loads(VAL_SPLIT_PATH.read_text())
    val_ids = split["val"]
    if args.limit:
        val_ids = val_ids[:args.limit]
    store = preload_wells(val_ids, "train")
    eval_ids = [wid for wid in sorted(store) if store[wid].n - store[wid].ps >= 1]
    # 近傍 offset well 特徴 + memory ソース（学習と同条件: プール=train のみ）
    from dataset import compute_offset_features, attach_field
    pool = preload_wells(split["train"], "train")
    cov = compute_offset_features(store, pool, exclude_self=False)
    f_cov = attach_field(store, Path(__file__).resolve().parent / "field_dump.npz")
    print(f"val wells loaded={len(store)}  with prediction region={len(eval_ids)}  "
          f"offset cov={cov}/{len(store)}  field cov={f_cov}/{len(store)}\n")

    # 1) teacher forcing 1 窓（train と同じプロトコル）
    tf_rmse, tf_pw = evaluate_teacher_forcing(
        model, store, stats, cfg, device, amp_dtype, eval_ids)
    # 2) 自己回帰 carry（全 val 坑井, 本番と同形）
    ar_rmse, base_rmse, ar_pw = evaluate_autoreg_perwell(
        model, store, stats, cfg, device, amp_dtype, eval_ids)

    tf_w = [r for _, r, _ in tf_pw]
    ar_w = [r for _, r, _ in ar_pw]

    print("=" * 64)
    print(f"baseline (anchor dip 一定)        : {base_rmse:7.2f} ft")
    print(f"val_tf   (teacher forcing, 1 窓)   : {tf_rmse:7.2f} ft   "
          f"[per-well p50={pct(tf_w,50):.1f} p90={pct(tf_w,90):.1f} max={max(tf_w):.1f}]")
    print(f"val_autoreg (carry, 全{len(eval_ids)}坑井) : {ar_rmse:7.2f} ft   "
          f"[per-well p50={pct(ar_w,50):.1f} p90={pct(ar_w,90):.1f} max={max(ar_w):.1f}]")
    print("-" * 64)
    print(f"carry 累積による悪化 (autoreg - tf): {ar_rmse - tf_rmse:+7.2f} ft")
    print("=" * 64)

    # offset 有無別の内訳（README 必須チェック: offset 無し坑井が劣化していないか）
    with_off = {wid for wid in eval_ids if store[wid].off_srcs}
    without_off = {wid for wid in eval_ids if not store[wid].off_srcs}
    for label, wids in (("offset あり", with_off), ("offset 無し", without_off)):
        r_ar, k_ar = pt_weighted(ar_pw, wids)
        r_tf, _ = pt_weighted(tf_pw, wids)
        print(f"{label} ({k_ar}坑井): autoreg={r_ar:7.2f}ft  tf={r_tf:7.2f}ft")

    # ワースト坑井（carry）トップ10
    ar_sorted = sorted(ar_pw, key=lambda x: -x[1])[:10]
    print("\nworst autoreg wells (wid, rmse_ft, n_pred, offset):")
    for wid, r, npred in ar_sorted:
        tf_r = next((rr for ww, rr, _ in tf_pw if ww == wid), float("nan"))
        has = "off" if store[wid].off_srcs else "---"
        print(f"  {wid}  carry={r:7.2f}  tf={tf_r:7.2f}  n={npred}  [{has}]")


if __name__ == "__main__":
    main()
