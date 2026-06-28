"""train.py — dip 残差 Transformer の学習・推論（実行スクリプト）

学習:
  uv run python e_transformer_features/train.py                 # フル学習
  uv run python e_transformer_features/train.py --limit 40 --epochs 2   # 動作確認
推論（提出生成）:
  uv run python e_transformer_features/train.py --mode predict

設計の要点は dataset.py / model.py の docstring と CLAUDE.md を参照。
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
    FEAT_ROOT, HORIZ_DIM, TYPEWELL_DIM, DIP_SCALE,
    WindowDataset, collate_fn, preload_wells, build_window,
    load_feature_stats, compute_feature_stats,
)
from model import WellDipTransformer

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
    # データ / 窓
    L: int = 1536
    tw_max: int = 1024
    min_known: int = 64
    min_pred: int = 64
    type1_prob: float = 0.34
    val_known_len: int = 256
    val_ratio: float = 0.2
    # モデル
    d_model: int = 192
    nhead: int = 8
    enc_layers: int = 2
    dec_layers: int = 4
    ffn: int = 512
    dropout: float = 0.1
    # 学習
    batch_size: int = 4
    accum_steps: int = 4          # 実効バッチ = 16
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    patience: int = 6             # early stopping
    seed: int = 42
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
    ax.set_title("Learning curve — dip residual Transformer")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(CURVE_PATH, dpi=120)
    plt.close(fig)
    print(f"learning curve -> {CURVE_PATH}")


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------
def build_model(cfg: Config, device) -> WellDipTransformer:
    return WellDipTransformer(
        horiz_dim=HORIZ_DIM, typewell_dim=TYPEWELL_DIM,
        d_model=cfg.d_model, nhead=cfg.nhead,
        num_encoder_layers=cfg.enc_layers, num_decoder_layers=cfg.dec_layers,
        dim_feedforward=cfg.ffn, dropout=cfg.dropout,
        max_len=max(cfg.L, cfg.tw_max) + 16,
    ).to(device)


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype) -> tuple[float, float]:
    """検証 RMSE(ft) と baseline-only RMSE(ft) を返す。"""
    model.eval()
    se = n = base_se = 0.0
    for batch in loader:
        horiz = batch["horiz"].to(device); tw = batch["typewell"].to(device)
        hpad = batch["horiz_pad"].to(device); tpad = batch["typewell_pad"].to(device)
        target = batch["target"].to(device); mask = batch["loss_mask"].to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(horiz, tw, hpad, tpad).float()
        m = mask > 0.5
        if m.sum() == 0:
            continue
        diff = (pred[m] - target[m]) * DIP_SCALE
        se += float((diff * diff).sum()); n += int(m.sum())
        base_se += float(((target[m] * DIP_SCALE) ** 2).sum())  # 予測=0 のとき
    if n == 0:
        return float("nan"), float("nan")
    return math.sqrt(se / n), math.sqrt(base_se / n)


def train(cfg: Config, limit: int | None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    print(f"device={device}  amp={amp_dtype}")
    set_seed(cfg.seed)

    wells = list_train_wells()
    if limit:
        wells = wells[:limit]
    stats = load_feature_stats(wells)
    print("feature_stats:", stats)
    train_ids, val_ids = split_wells(wells, cfg.val_ratio, cfg.seed)
    print(f"train wells={len(train_ids)}  val wells={len(val_ids)}")

    print("preloading wells into RAM ...")
    train_store = preload_wells(train_ids, "train")
    val_store = preload_wells(val_ids, "train")

    train_ds = WindowDataset(train_store, stats, mode="train", L=cfg.L, tw_max=cfg.tw_max,
                             min_known=cfg.min_known, min_pred=cfg.min_pred,
                             type1_prob=cfg.type1_prob, seed=cfg.seed)
    val_ds = WindowDataset(val_store, stats, mode="val", L=cfg.L, tw_max=cfg.tw_max,
                           min_known=cfg.min_known, min_pred=cfg.min_pred,
                           val_known_len=cfg.val_known_len)
    print(f"train windows/epoch={len(train_ds)}  val windows={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=cfg.num_workers,
                              pin_memory=(device.type == "cuda"), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=cfg.num_workers,
                            pin_memory=(device.type == "cuda"))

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
        model.train()
        optim.zero_grad(set_to_none=True)
        run_se = run_n = 0.0
        for it, batch in enumerate(train_loader):
            horiz = batch["horiz"].to(device); tw = batch["typewell"].to(device)
            hpad = batch["horiz_pad"].to(device); tpad = batch["typewell_pad"].to(device)
            target = batch["target"].to(device); mask = batch["loss_mask"].to(device)

            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(horiz, tw, hpad, tpad)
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
        val_rmse, base_rmse = evaluate(model, val_loader, device, amp_dtype)
        improved = val_rmse < best_rmse
        mark = " *" if improved else ""
        print(f"[epoch {epoch:3d}] lr={sched.get_last_lr()[0]:.2e}  "
              f"train_rmse={train_rmse:7.2f}ft  val_rmse={val_rmse:7.2f}ft  "
              f"(baseline={base_rmse:7.2f}ft){mark}")

        history.append({"epoch": epoch, "lr": sched.get_last_lr()[0],
                        "train_rmse": train_rmse, "val_rmse": val_rmse,
                        "base_rmse": base_rmse})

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

    rows = []
    for wid in test_ids:
        w = store[wid]
        n, ps, L = w.n, w.ps, min(cfg.L, w.n)
        cur = ps
        while cur < n:
            a = cur - 1
            known_len = min(a + 1, cfg.val_known_len)
            s = a - known_len + 1
            e = min(n, a + 1 + (L - known_len))
            feat, twf, _, _ = build_window(w, s, e, a, stats, cfg.tw_max)
            horiz = torch.from_numpy(feat).unsqueeze(0).to(device)
            tw = torch.from_numpy(twf).unsqueeze(0).to(device)
            hpad = torch.zeros(1, feat.shape[0], dtype=torch.bool, device=device)
            tpad = torch.zeros(1, twf.shape[0], dtype=torch.bool, device=device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(horiz, tw, hpad, tpad).float().cpu().numpy()[0]
            dip_a = float(w.dip[a]) if not np.isnan(w.dip[a]) else 0.0
            # 予測区間 (a, e) を埋める。w.dip に書き戻して次窓のアンカーに反映（carry）。
            for t in range(a + 1, e):
                dip_resid_t = pred[t - s] * DIP_SCALE + dip_a
                w.dip[t] = dip_resid_t
                tvt = float(w.baseline[t] + dip_resid_t)
                rows.append((f"{wid}_{t}", tvt))
            cur = e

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
    ap.add_argument("--L", type=int, default=None)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    cfg = Config()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.L is not None:
        cfg.L = args.L
    if args.no_amp:
        cfg.amp = False

    if args.mode == "train":
        train(cfg, args.limit)
    else:
        predict(cfg)


if __name__ == "__main__":
    main()
