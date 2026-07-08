"""train.py — field 還流版 dip 残差 Transformer の学習・推論（p_field_reflux）

ROADMAP レバー2。k_offset_attention との差分は
「ch16/17 の手作り K=3 転写 → OK kriging field（o_gp）＋較正済み σ 信頼度」
の一点のみ（dataset.py 参照）。モデル・窓・マスク・拡張・val 分割(seed42)・学習率は
k_ と同一に固定し、field 還流の効果を単離して比較する。

前提: make_field_dump.py を先に実行して field_dump.npz を作っておくこと
（train 坑井は leave-one-out 済み）。

比較基準: k_ の best val_rmse **14.44ft**（48坑井 autoreg carry, 同一 val 分割）。
期待値（ROADMAP）: モデル単体 14.4 → 12 台なら OK レシピブレンド後 11 切りも。

学習:
  uv run python p_field_reflux/train.py                 # フル学習
  uv run python p_field_reflux/train.py --limit 40 --epochs 1   # 動作確認・VRAM 計測

損失は予測区間（mask_flag==1）のみの masked MSE。報告 RMSE は ft 換算（×DIP_SCALE）。
"""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    FEAT_ROOT, HORIZ_DIM, TYPEWELL_DIM, OFF_MEM_DIM, DIP_SCALE,
    WindowDataset, collate_fn, preload_wells, build_window, build_offset_memory,
    load_feature_stats, compute_feature_stats, compute_offset_features, attach_field,
)
from model import WellOffsetTransformer

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "best_model.pt"
VAL_SPLIT_PATH = HERE / "val_wells.json"
SUBMIT_PATH = HERE / "submission.csv"
CURVE_PATH = HERE / "learning_curve.png"
HISTORY_PATH = HERE / "history.json"


# ---------------------------------------------------------------------------
# 設定
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # データ / 窓（i_ と同一に固定 → offset memory だけの効果を比較）
    L: int = 3072
    tw_max: int = 1024
    min_known: int = 64
    min_pred: int = 64
    type1_prob: float = 0.34
    val_known_len: int = 256
    val_ratio: float = 0.2
    carry_smooth: int = 7
    val_eval_limit: int = 48
    dip_drift_ft: float = 6.0
    dip_jitter_ft: float = 2.0
    # モデル（i_ と同一サイズ。memory は typewell≤1024 + offset≤1536 の連結）
    d_model: int = 192
    nhead: int = 8
    enc_layers: int = 2
    dec_layers: int = 4
    ffn: int = 512
    dropout: float = 0.1
    # 学習（i_ と同一）
    batch_size: int = 2
    accum_steps: int = 8          # 実効バッチ = 16
    epochs: int = 40
    lr: float = 6e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_frac: float = 0.1
    patience: int = 10
    seed: int = 42                # val 分割の seed（i_ と共通の val で比較）
    model_seed: int = 42
    tag: str = ""
    num_workers: int = 0
    amp: bool = True


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 損失 / 指標
# ---------------------------------------------------------------------------
def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """予測区間（mask>0.5）のみの MSE。有効点が無ければ None。"""
    m = mask > 0.5
    if m.sum() == 0:
        return None
    diff = pred[m] - target[m]
    return (diff * diff).mean()


# ---------------------------------------------------------------------------
# well 一覧 / 分割
# ---------------------------------------------------------------------------
def list_train_wells() -> list[str]:
    d = FEAT_ROOT / "train" / "horizontal"
    return sorted(p.name.split("__")[0] for p in d.glob("*__horizontal.csv"))


def split_wells(wells: list[str], val_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    wells = list(wells)
    rng.shuffle(wells)
    n_val = max(1, int(len(wells) * val_ratio))
    val = sorted(wells[:n_val])
    train = sorted(wells[n_val:])
    VAL_SPLIT_PATH.write_text(json.dumps({"val": val, "train": train}, indent=2))
    return train, val


# ---------------------------------------------------------------------------
# 学習曲線の描画
# ---------------------------------------------------------------------------
def plot_learning_curve(history: list[dict], best_epoch: int, best_rmse: float):
    """epoch ごとの train/val/baseline RMSE を描画して PNG 保存する。"""
    import matplotlib
    matplotlib.use("Agg")  # ヘッドレス環境向け
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    train_rmse = [h["train_rmse"] for h in history]
    val_rmse = [h["val_rmse"] for h in history]
    base_rmse = [h["base_rmse"] for h in history]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(epochs, train_rmse, label="train RMSE", color="tab:blue", marker=".")
    ax.plot(epochs, val_rmse, label="val RMSE", color="tab:orange", marker=".")
    ax.plot(epochs, base_rmse, label="baseline RMSE (pred=0)",
            color="tab:gray", linestyle="--", alpha=0.7)

    # best val をマーク
    ax.scatter([best_epoch], [best_rmse], color="red", zorder=5, s=80,
               label=f"best val={best_rmse:.2f}ft @ep{best_epoch}")
    ax.annotate(f"{best_rmse:.2f}ft", (best_epoch, best_rmse),
                textcoords="offset points", xytext=(0, 10),
                ha="center", color="red", fontweight="bold")

    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE (ft)")
    ax.set_title("Learning curve — dip residual Transformer (offset attention)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(CURVE_PATH, dpi=120)
    plt.close(fig)
    print(f"learning curve -> {CURVE_PATH}")


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------
def build_model(cfg: Config, device) -> WellOffsetTransformer:
    return WellOffsetTransformer(
        horiz_dim=HORIZ_DIM, typewell_dim=TYPEWELL_DIM, offset_dim=OFF_MEM_DIM,
        d_model=cfg.d_model, nhead=cfg.nhead,
        num_encoder_layers=cfg.enc_layers, num_decoder_layers=cfg.dec_layers,
        dim_feedforward=cfg.ffn, dropout=cfg.dropout,
        max_len=max(cfg.L, cfg.tw_max) + 16,
    ).to(device)


@torch.no_grad()
def autoreg_fill(model, w, cfg, stats, device, amp_dtype):
    """w.dip[ps:] を自己回帰スライド推論で埋める（破壊的更新）。

    各窓のアンカー dip を直前窓の予測で carry する本番推論そのもの。
    窓ごとに offset memory も構築して与える（i_ との差分はこの 1 点）。
    carry_smooth>0 のとき、予測 dip 末尾を平滑化してから次窓の既知文脈に流す。
    """
    n, ps, L = w.n, w.ps, min(cfg.L, w.n)
    cur = ps
    while cur < n:
        a = cur - 1
        known_len = min(a + 1, cfg.val_known_len)
        s = a - known_len + 1
        e = min(n, a + 1 + (L - known_len))
        feat, twf, _, _ = build_window(w, s, e, a, stats, cfg.tw_max)
        offm = build_offset_memory(w, s, e, a)
        horiz = torch.from_numpy(feat).unsqueeze(0).to(device)
        tw = torch.from_numpy(twf).unsqueeze(0).to(device)
        off = torch.from_numpy(offm).unsqueeze(0).to(device)
        hpad = torch.zeros(1, feat.shape[0], dtype=torch.bool, device=device)
        tpad = torch.zeros(1, twf.shape[0], dtype=torch.bool, device=device)
        opad = torch.zeros(1, offm.shape[0], dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(horiz, tw, off, hpad, tpad, opad).float().cpu().numpy()[0]
        dip_a = float(w.dip[a]) if not np.isnan(w.dip[a]) else 0.0
        seg = pred[(a + 1 - s):(e - s)] * DIP_SCALE + dip_a
        if cfg.carry_smooth and len(seg) >= 3:
            seg = pd.Series(seg).rolling(
                cfg.carry_smooth, center=True, min_periods=1).mean().to_numpy()
        w.dip[a + 1:e] = seg.astype(np.float32)
        cur = e


@torch.no_grad()
def evaluate_autoreg(model, store, stats, cfg, device, amp_dtype, well_ids) -> tuple[float, float]:
    """本番と同形の自己回帰 carry 推論で、予測区間 *全体* の RMSE(ft) を返す。

    既知区間のみ真 dip を残し予測区間を NaN にした作業配列で carry 推論し、
    真値 dip と突き合わせる。baseline_rmse は「アンカー dip 一定」の素朴予測。
    offset memory のソース（w.off_srcs）は pool 坑井の dip のコピーなので、
    w.dip の swap に影響されない（リークも汚染も無し）。
    """
    model.eval()
    se = n = base_se = 0.0
    for wid in well_ids:
        w = store[wid]
        if w.n - w.ps < 1:
            continue
        true_dip = w.dip.copy()
        work = true_dip.copy()
        work[w.ps:] = np.nan          # 予測区間は未知扱い（test と同じ）
        saved = w.dip
        w.dip = work
        try:
            autoreg_fill(model, w, cfg, stats, device, amp_dtype)
            pr = w.dip[w.ps:w.n]
            gt = true_dip[w.ps:w.n]
            valid = ~np.isnan(gt)
            if not valid.any():
                continue
            d = pr[valid] - gt[valid]
            se += float(np.sum(d * d)); n += int(valid.sum())
            dip_a0 = float(true_dip[w.ps - 1]) if not np.isnan(true_dip[w.ps - 1]) else 0.0
            bd = dip_a0 - gt[valid]   # アンカー dip 一定 = 何も予測しない場合
            base_se += float(np.sum(bd * bd))
        finally:
            w.dip = saved
    if n == 0:
        return float("nan"), float("nan")
    return math.sqrt(se / n), math.sqrt(base_se / n)


def train(cfg: Config, limit: int | None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    print(f"device={device}  amp={amp_dtype}")
    # 出力ファイルをタグ付き（アンサンブルで別々に保存）
    global CKPT_PATH, CURVE_PATH, HISTORY_PATH
    CKPT_PATH = HERE / f"best_model{cfg.tag}.pt"
    CURVE_PATH = HERE / f"learning_curve{cfg.tag}.png"
    HISTORY_PATH = HERE / f"history{cfg.tag}.json"
    set_seed(cfg.seed)   # まず分割 seed を固定（アンサンブル間で共通の val 分割）

    wells = list_train_wells()
    if limit:
        wells = wells[:limit]
    stats = load_feature_stats(wells)
    print("feature_stats:", stats)
    train_ids, val_ids = split_wells(wells, cfg.val_ratio, cfg.seed)
    print(f"train wells={len(train_ids)}  val wells={len(val_ids)}")
    # 分割後にモデル seed へ切替（初期化・shuffle・窓サンプリングだけ多様化）
    set_seed(cfg.model_seed)
    print(f"model_seed={cfg.model_seed}  tag='{cfg.tag}'")

    print("preloading wells into RAM ...")
    train_store = preload_wells(train_ids, "train")
    val_store = preload_wells(val_ids, "train")

    # 近傍 offset well 特徴 + memory ソース（リーク回避: プールは train のみ）。
    #   train ターゲット: プール=train, 自己除外  /  val ターゲット: プール=train
    cov_tr = compute_offset_features(train_store, train_store, exclude_self=True)
    cov_va = compute_offset_features(val_store, train_store, exclude_self=False)
    print(f"offset features: train cov={cov_tr}/{len(train_store)}  "
          f"val cov={cov_va}/{len(val_store)}")

    # OK kriging field（ch16/17）。train は make_field_dump 側で leave-one-out 済み。
    fdump = HERE / "field_dump.npz"
    f_tr = attach_field(train_store, fdump)
    f_va = attach_field(val_store, fdump)
    print(f"field attach: train cov={f_tr}/{len(train_store)}  "
          f"val cov={f_va}/{len(val_store)}")

    train_ds = WindowDataset(train_store, stats, mode="train", L=cfg.L, tw_max=cfg.tw_max,
                             min_known=cfg.min_known, min_pred=cfg.min_pred,
                             type1_prob=cfg.type1_prob, seed=cfg.model_seed,
                             dip_drift_ft=cfg.dip_drift_ft, dip_jitter_ft=cfg.dip_jitter_ft)
    print(f"train windows/epoch={len(train_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=cfg.num_workers,
                              pin_memory=(device.type == "cuda"), drop_last=True)

    # 自己回帰 val 用の坑井 subset（予測区間がある坑井を決定的に選ぶ）
    eval_ids = [wid for wid in sorted(val_store) if val_store[wid].n - val_store[wid].ps >= 1]
    eval_ids = eval_ids[:cfg.val_eval_limit]
    print(f"autoregressive val on {len(eval_ids)} wells (full prediction region w/ carry)")

    model = build_model(cfg, device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"model params={n_param/1e6:.2f}M")
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    steps_per_epoch = max(1, len(train_loader) // cfg.accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(total_steps * cfg.warmup_frac))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    best_rmse = float("inf")
    best_epoch = 0
    bad = 0
    history: list[dict] = []
    for epoch in range(1, cfg.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        optim.zero_grad(set_to_none=True)
        run_se = run_n = 0.0
        for it, batch in enumerate(train_loader):
            horiz = batch["horiz"].to(device); tw = batch["typewell"].to(device)
            off = batch["offmem"].to(device)
            hpad = batch["horiz_pad"].to(device); tpad = batch["typewell_pad"].to(device)
            opad = batch["offmem_pad"].to(device)
            target = batch["target"].to(device); mask = batch["loss_mask"].to(device)

            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(horiz, tw, off, hpad, tpad, opad)
            loss = masked_mse(pred.float(), target, mask)
            if loss is None:
                continue
            (loss / cfg.accum_steps).backward()

            if (it + 1) % cfg.accum_steps == 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)

            with torch.no_grad():
                m = mask > 0.5
                if m.sum() > 0:
                    d = (pred.float()[m] - target[m]) * DIP_SCALE
                    run_se += float((d * d).sum()); run_n += int(m.sum())

        train_rmse = math.sqrt(run_se / run_n) if run_n else float("nan")
        val_rmse, base_rmse = evaluate_autoreg(
            model, val_store, stats, cfg, device, amp_dtype, eval_ids)
        vram = (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else 0.0
        improved = val_rmse < best_rmse
        mark = " *" if improved else ""
        print(f"[epoch {epoch:3d}] lr={sched.get_last_lr()[0]:.2e}  "
              f"train_rmse={train_rmse:7.2f}ft  val_rmse={val_rmse:7.2f}ft  "
              f"(baseline={base_rmse:7.2f}ft)  vram={vram:.2f}GB{mark}")

        history.append({"epoch": epoch, "lr": sched.get_last_lr()[0],
                        "train_rmse": train_rmse, "val_rmse": val_rmse,
                        "base_rmse": base_rmse, "vram_gb": vram})

        if improved:
            best_rmse = val_rmse
            best_epoch = epoch
            bad = 0
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                        "stats": stats, "val_rmse": best_rmse}, CKPT_PATH)
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"early stopping (patience={cfg.patience})")
                break

    print(f"done. best val_rmse={best_rmse:.2f}ft @ epoch {best_epoch}  -> {CKPT_PATH}")

    # 学習履歴と学習曲線を出力
    HISTORY_PATH.write_text(json.dumps(
        {"best_epoch": best_epoch, "best_val_rmse": best_rmse, "history": history},
        indent=2))
    print(f"history -> {HISTORY_PATH}")
    if history:
        plot_learning_curve(history, best_epoch, best_rmse)


# ---------------------------------------------------------------------------
# 推論（提出生成）
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(cfg: Config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    ckpt = torch.load(CKPT_PATH, map_location=device)
    stats = ckpt["stats"]
    model = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {CKPT_PATH} (val_rmse={ckpt.get('val_rmse'):.2f}ft)")

    test_ids = sorted(p.name.split("__")[0]
                      for p in (FEAT_ROOT / "test" / "horizontal").glob("*__horizontal.csv"))
    store = preload_wells(test_ids, "test", is_test=True)

    # 近傍 offset well: プール=全 train 坑井（dip 既知）。test の XY は全区間既知。
    train_ids = list_train_wells()
    print(f"preloading {len(train_ids)} train wells as offset pool ...")
    pool = preload_wells(train_ids, "train")
    cov = compute_offset_features(store, pool, exclude_self=True)
    print(f"offset features: test cov={cov}/{len(store)}")

    # OK kriging field: test 用 dump（pool=全 773 train で make_field_dump 相当を実行）が必要。
    fdump_test = HERE / "field_dump_test.npz"
    if not fdump_test.exists():
        raise FileNotFoundError(
            f"{fdump_test} が無い。test 提出前に make_field_dump.py の test 版を実行すること")
    f_cov = attach_field(store, fdump_test)
    print(f"field attach: test cov={f_cov}/{len(store)}")

    rows = []
    for wid in test_ids:
        w = store[wid]
        autoreg_fill(model, w, cfg, stats, device, amp_dtype)   # w.dip[ps:] を carry 埋め
        for t in range(w.ps, w.n):
            rows.append((f"{wid}_{t}", float(w.baseline[t] + w.dip[t])))

    sub = pd.DataFrame(rows, columns=["id", "tvt"])
    # sample_submission の id 順に揃える
    sample = pd.read_csv(FEAT_ROOT.parent / "sample_submission.csv")
    sub = sample[["id"]].merge(sub, on="id", how="left")
    missing = sub["tvt"].isna().sum()
    print(f"submission rows={len(sub)}  missing tvt={missing}")
    sub.to_csv(SUBMIT_PATH, index=False)
    print(f"saved -> {SUBMIT_PATH}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "predict"], default="train")
    ap.add_argument("--limit", type=int, default=None, help="使用 well 数を制限(動作確認)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--accum-steps", type=int, default=None)
    ap.add_argument("--L", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--enc-layers", type=int, default=None)
    ap.add_argument("--dec-layers", type=int, default=None)
    ap.add_argument("--ffn", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--model-seed", type=int, default=None, help="初期化/窓 seed(アンサンブル)")
    ap.add_argument("--tag", type=str, default=None, help="出力接尾辞(例 _s43)")
    args = ap.parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.accum_steps is not None:
        cfg.accum_steps = args.accum_steps
    if args.L is not None:
        cfg.L = args.L
    if args.d_model is not None:
        cfg.d_model = args.d_model
    if args.enc_layers is not None:
        cfg.enc_layers = args.enc_layers
    if args.dec_layers is not None:
        cfg.dec_layers = args.dec_layers
    if args.ffn is not None:
        cfg.ffn = args.ffn
    if args.lr is not None:
        cfg.lr = args.lr
    if args.no_amp:
        cfg.amp = False
    if args.model_seed is not None:
        cfg.model_seed = args.model_seed
    if args.tag is not None:
        cfg.tag = args.tag

    if args.mode == "train":
        train(cfg, args.limit)
    else:
        predict(cfg)


if __name__ == "__main__":
    main()
