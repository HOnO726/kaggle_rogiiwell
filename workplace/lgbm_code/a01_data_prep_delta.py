from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

dataset_path = Path("../data")
train_set_path = dataset_path / "train"
train_prep_path = dataset_path / "train_prep"
train_horizontals = train_set_path.glob("*_horizontal_well.csv")
if train_horizontals:
    print("ok")
    train_horizontals = list(train_horizontals)
    print(len(train_horizontals))
else:
    print("no")



for train_horizontal in tqdm(train_horizontals):
    train_delta_single = []
    raw_train_data = pd.read_csv(str(train_horizontal), header=0)
    well_id = train_horizontal.stem.split("_")[0]
    for i in range(len(raw_train_data)-1):
        delta_md = raw_train_data.loc[i+1, "MD"] - raw_train_data.loc[i, "MD"]
        delta_x = raw_train_data.loc[i+1, "X"] - raw_train_data.loc[i, "X"]
        delta_y = raw_train_data.loc[i+1, "Y"] - raw_train_data.loc[i, "Y"]
        delta_z = raw_train_data.loc[i+1, "Z"] - raw_train_data.loc[i, "Z"]
        delta_gr = raw_train_data.loc[i+1, "GR"] - raw_train_data.loc[i, "GR"]
        delta_tilt = delta_z / delta_md
        delta_xy = np.sqrt(delta_x**2 + delta_y**2)
        delta_tvt = raw_train_data.loc[i+1, "TVT"] - raw_train_data.loc[i, "TVT"]
        train_delta_single.append({
            "delta_MD": delta_md,
            "delta_X": delta_x,
            "delta_Y": delta_y,
            "delta_Z": delta_z,
            "delta_GR": delta_gr,
            "GR_0": raw_train_data.loc[i, "GR"],
            "GR_1": raw_train_data.loc[i+1, "GR"],
            "delta_tilt": delta_tilt,
            "delta_TVT": delta_tvt
        })
    train_delta_df = pd.DataFrame(train_delta_single)
    train_delta_df.to_csv(train_prep_path / f"train_prep_delta/{well_id}_delta.csv", index=False)

