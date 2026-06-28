import sys
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from d01_transformer_cross_attention import WellCrossAttentionTransformer
from d02_transformer_dataload_cross import CrossWellDataset, crosswell_collate_fn

# ---- 設定 ----
DATA_PATH = Path("../data/train")
SAVE_PATH = Path("../data/models/cross_attention_best.pth")
BATCH_SIZE = 4
EPOCHS = 1
LR = 1e-3
VAL_RATIO = 0.2
GRAD_CLIP = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask_flag: torch.Tensor) -> torch.Tensor:
    """mask_flag==1 の位置（予測対象）のみで MSE を計算する。"""
    valid = mask_flag == 1
    if not valid.any():
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    return nn.functional.mse_loss(pred[valid], target[valid])


def run_epoch(model, loader, optimizer, device, train: bool) -> float:
    model.train() if train else model.eval()
    total_loss = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    print("setting complete epoch run")
    with ctx:
        for batch in loader:
            if batch[0] is None:
                continue
            horiz_X, typewell_X, tw_pad_mask, mask_flag, data_y = [
                t.to(device) if t is not None else None for t in batch
            ]
            print("data loaded to device")

            try:
                pred = model(horiz_X, typewell_X, typewell_key_padding_mask=tw_pad_mask)
            except Exception:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                raise
            loss = masked_mse(pred, data_y, mask_flag)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"device: {DEVICE}")

    # ---- データ分割 ----
    dataset = CrossWellDataset(DATA_PATH)
    n_val = max(1, int(len(dataset) * VAL_RATIO))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    print(f"wells — train: {n_train}, val: {n_val}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=crosswell_collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=crosswell_collate_fn
    )

    # ---- モデル・オプティマイザ ----
    model = WellCrossAttentionTransformer(
        horiz_input_dim=CrossWellDataset.HORIZ_INPUT_DIM,
        typewell_input_dim=CrossWellDataset.TYPEWELL_INPUT_DIM,
    ).to(DEVICE)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # ---- 学習ループ ----
    best_val_loss = float("inf")
    print("start")
    for epoch in range(1, EPOCHS + 1):
        print(f"epoch{epoch:3d}")
        train_loss = run_epoch(model, train_loader, optimizer, DEVICE, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, DEVICE, train=False)
        print("before scheduler step")
        scheduler.step()
        print("after scheduler step")

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            torch.save(model.state_dict(), SAVE_PATH)

        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:3d}/{EPOCHS}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}{marker}"
        )

    print(f"\nbest val MSE: {best_val_loss:.4f}")
    print(f"model saved → {SAVE_PATH}")


if __name__ == "__main__":
    main()
