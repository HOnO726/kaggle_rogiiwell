from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class CrossWellDataset(Dataset):
    """
    horizontal_well を時系列 query、typewell を参照 memory として扱うデータセット。

    horizontal 入力特徴: [MD, X, Y, Z, GR, masked_TVT, mask_flag]  (7次元)
    typewell 入力特徴:   [TVT, GR]                                   (2次元)

    マスキング: 訓練時に mask_start 以降の TVT を 0 にし、
               mask_flag=1 でマスク箇所を示す。
    """

    HORIZ_INPUT_DIM = 7
    TYPEWELL_INPUT_DIM = 2
    MAX_HORIZ_LEN = 1024    # horizontal: attention は O(T²) なので上限を設定
    MAX_TYPEWELL_LEN = 512  # typewell: cross-attention の key 長にも上限を設定

    def __init__(self, data_path: Path):
        self.file_paths = sorted(data_path.glob("*_horizontal_well.csv"))

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        horiz_path = self.file_paths[idx]
        typewell_path = Path(
            str(horiz_path).replace("_horizontal_well.csv", "_typewell.csv")
        )

        horiz = pd.read_csv(horiz_path)[["MD", "X", "Y", "Z", "GR", "TVT"]]
        horiz = horiz.ffill().bfill().fillna(0)
        typewell = pd.read_csv(typewell_path)[["TVT", "GR"]]
        typewell = typewell.ffill().bfill().fillna(0)

        # typewell も長すぎる場合はランダムウィンドウで切り出す
        if len(typewell) > self.MAX_TYPEWELL_LEN:
            tw_start = np.random.randint(0, len(typewell) - self.MAX_TYPEWELL_LEN + 1)
            typewell = typewell.iloc[tw_start : tw_start + self.MAX_TYPEWELL_LEN].reset_index(drop=True)

        # horizontal が長すぎる場合はランダムウィンドウで切り出す
        if len(horiz) > self.MAX_HORIZ_LEN:
            win_start = np.random.randint(0, len(horiz) - self.MAX_HORIZ_LEN + 1)
            horiz = horiz.iloc[win_start : win_start + self.MAX_HORIZ_LEN].reset_index(drop=True)

        data_y = horiz["TVT"].values.astype(np.float32)
        T = len(horiz)

        mask_start = np.random.randint(int(T * 0.1), int(T * 0.6))
        masked_tvt = data_y.copy()
        masked_tvt[mask_start:] = 0.0
        mask_flag = np.zeros(T, dtype=np.float32)
        mask_flag[mask_start:] = 1.0

        horiz_feats = horiz.drop(columns=["TVT"]).values.astype(np.float32)  # (T, 5)
        horiz_X = np.concatenate(
            [horiz_feats, masked_tvt[:, None], mask_flag[:, None]], axis=1
        )  # (T, 7)

        typewell_X = typewell[["TVT", "GR"]].values.astype(np.float32)  # (T_tw, 2)

        return (
            torch.from_numpy(horiz_X),       # (T_h, 7)
            torch.from_numpy(typewell_X),    # (T_tw, 2)
            torch.from_numpy(mask_flag),     # (T_h,) — 1=masked
            torch.from_numpy(data_y),        # (T_h,) — 正解TVT
        )


def crosswell_collate_fn(batch):
    """
    可変長の horizontal / typewell シーケンスを max 長にパディング。

    戻り値:
        horiz_X:           (B, T_h_max, 7)
        typewell_X:        (B, T_tw_max, 2)
        tw_pad_mask:       (B, T_tw_max) — padding位置はTrue（TransformerのキーマスクとしてそのままOK）
        mask_flag:         (B, T_h_max) — 1=masked、パディング部分は-1
        data_y:            (B, T_h_max) — パディング部分は0
    """
    if not batch:
        return None, None, None, None, None

    horiz_Xs, typewell_Xs, mask_flags, data_ys = zip(*batch)

    max_horiz = max(x.shape[0] for x in horiz_Xs)
    max_tw = max(x.shape[0] for x in typewell_Xs)

    padded_horiz = []
    padded_typewell = []
    padded_mask_flags = []
    padded_data_ys = []
    tw_pad_masks = []

    for horiz_X, typewell_X, mask_flag, data_y in zip(
        horiz_Xs, typewell_Xs, mask_flags, data_ys
    ):
        h_pad = max_horiz - horiz_X.shape[0]
        tw_pad = max_tw - typewell_X.shape[0]

        # 2D テンソル: (T, F) → (0, 0, 0, pad) で時間軸をパディング
        padded_horiz.append(F.pad(horiz_X, (0, 0, 0, h_pad)))
        padded_typewell.append(F.pad(typewell_X, (0, 0, 0, tw_pad)))

        # 1D テンソル
        padded_mask_flags.append(F.pad(mask_flag, (0, h_pad), value=-1))
        padded_data_ys.append(F.pad(data_y, (0, h_pad), value=0))

        # typewell の padding マスク（True=padding）
        tw_mask = torch.zeros(typewell_X.shape[0], dtype=torch.bool)
        tw_pad_masks.append(F.pad(tw_mask.float(), (0, tw_pad), value=1.0).bool())

    return (
        torch.stack(padded_horiz),      # (B, T_h_max, 7)
        torch.stack(padded_typewell),   # (B, T_tw_max, 2)
        torch.stack(tw_pad_masks),      # (B, T_tw_max)
        torch.stack(padded_mask_flags), # (B, T_h_max)
        torch.stack(padded_data_ys),    # (B, T_h_max)
    )
