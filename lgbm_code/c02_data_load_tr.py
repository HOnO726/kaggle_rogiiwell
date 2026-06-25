from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import random
import numpy as np

# Transformer用
class TVT_Dataset(Dataset):
    def __init__(self, data_path:Path):
        self.file_path_all = list(data_path.glob('*_horizontal_well.csv'))
        self.file_path_all.sort()
        self.data = pd.read_csv(self.file_path_all[0])  # 最初のファイルを読み込む
        self.X_proto = self.data.drop(columns=['TVT','TVT_input']).values
        self.y_proto = self.data['TVT'].values
        self.num_features = self.X_proto.shape[1]


    def __len__(self):
        return len(self.file_path_all)

    def __getitem__(self, idx):
        horizon_data = pd.read_csv(str(self.file_path_all[idx]))
        typewell_data = pd.read_csv(str(self.file_path_all[idx]).replace('_horizontal_well.csv', '_typewell.csv'))
        horizon_data = horizon_data[['MD','X','Y','Z','GR','TVT']]
        horizon_data = horizon_data.ffill().bfill().fillna(0)
        print(f"file_data shape{horizon_data.shape}, columns:{horizon_data.columns}")
        data_length = len(horizon_data)
        mask_start = random.randint(int(data_length*0.1), int(data_length*0.6))
        data_X = horizon_data.select_dtypes(include=[np.number]).drop(columns=['TVT']).values
        print(f"data_X type:{type(data_X)}, shape:{data_X.shape}")
        data_y = horizon_data['TVT'].values
        masked_y = data_y.copy()
        masked_y[mask_start:] = 0  # マスク部分を0にする
        data_mask = np.zeros_like(data_y)
        data_mask[mask_start:] = 1  # マスク部分を1にする

        data_X = torch.from_numpy(data_X)
        masked_y = torch.from_numpy(masked_y)
        data_mask = torch.from_numpy(data_mask)
        data_y = torch.from_numpy(data_y)
        return data_X, masked_y, data_mask, data_y

def collate_fn(batch):
    # 時系列の長さを揃える
    if len(batch) == 0:
        return None, None, None, None
    elif len(batch) == 1:
        data_X, masked_y, data_mask, data_y = batch[0]
        return data_X.unsqueeze(0), masked_y.unsqueeze(0), data_mask.unsqueeze(0), data_y.unsqueeze(0)
    data_Xs, masked_ys, data_masks, data_ys = zip(*batch)
    max_length = max([x.shape[0] for x in data_Xs])
    padded_data_Xs = []
    padded_masked_ys = []
    padded_data_masks = []
    padded_data_ys = []
    for data_X, masked_y, data_mask, data_y in zip(data_Xs, masked_ys, data_masks, data_ys):
        pad_length = max_length - data_X.shape[0]
        padded_data_Xs.append(F.pad(data_X, (0, pad_length), value=0))
        padded_masked_ys.append(F.pad(masked_y, (0, pad_length), value=0))
        padded_data_masks.append(F.pad(data_mask, (0, pad_length), value=-1))  # paddingマスク部分は-1にする
        padded_data_ys.append(F.pad(data_y, (0, pad_length), value=0))
    return torch.stack(padded_data_Xs), torch.stack(padded_masked_ys), torch.stack(padded_data_masks), torch.stack(padded_data_ys)