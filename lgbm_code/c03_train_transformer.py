import torch
from torch.utils.data import DataLoader
from pathlib import Path

from c01_transformer_proto_model import WellTransformer
from c02_data_load_tr import TVT_Dataset, collate_fn

dataset_tvt = TVT_Dataset(Path("../data/train"))
dataloader_tvt = DataLoader(dataset_tvt, batch_size=4, shuffle=True, collate_fn=collate_fn)

model = WellTransformer(
    input_dim=dataset_tvt.num_features
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1):
    for batch in dataloader_tvt:
        print(batch.size())
        data_X, masked_y, mask, data_y = batch
        print(data_X.size(), masked_y.size(), mask.size(), data_y.size())
        break