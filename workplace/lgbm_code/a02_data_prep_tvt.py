from pathlib import Path
import pandas as pd
import numpy as np

dataset_path = Path("../data")
train_set_path = dataset_path / "train"
train_horizontals = train_set_path.glob("*_horizontal_well.csv")
if train_horizontals:
    print("ok")
    train_horizontals = list(train_horizontals)
    print(len(train_horizontals))
else:
    print("no")



for train_horizontal in train_horizontals:
    train_tvt_single = []
    raw_train_data = pd.read_csv(str(train_horizontal), header=0)
    well_id = train_horizontal.stem.split("_")[0]
    train_typewell = train_set_path / f"{well_id}_typewell.csv"
    raw_train_typewell = pd.read_csv(str(train_typewell), header=0)
    tvt_gr_typewell = np.ndarray([raw_train_typewell["GR"].values, raw_train_typewell["TVT"].values])
    for i in range(len(raw_train_data)):
        abs_md = raw_train_data.loc[i, "MD"]
        abs_x = raw_train_data.loc[i, "X"]
        abs_y = raw_train_data.loc[i, "Y"]
        abs_z = raw_train_data.loc[i, "Z"]
        abs_gr = raw_train_data.loc[i, "GR"]
        abs_tvt_input = raw_train_data.loc[i, "TVT_input"]
        # tvt_gr_typewellからabs_grに最も近いGRを見つけ、そのGRに対応するTVTを取得する
        abs_gr_diff = np.abs(tvt_gr_typewell[0] - abs_gr)
        closest_gr_index = np.argmin(abs_gr_diff)
        second_closest_gr_index = np.argsort(abs_gr_diff)[1]  # 2番目に近いGRのインデックス
        tvt_from_typewell = tvt_gr_typewell[1][closest_gr_index]
        tvt_from_typewell_second = tvt_gr_typewell[1][second_closest_gr_index]
        abs_tvt = raw_train_data.loc[i, "TVT"]
        train_tvt_single.append({
            "MD": abs_md,
            "X": abs_x,
            "Y": abs_y,
            "Z": abs_z,
            "GR": abs_gr,
            "TVT_input": abs_tvt_input,
            "TVT_from_typewell": tvt_from_typewell,
            "TVT_from_typewell_second": tvt_from_typewell_second,
            "TVT": abs_tvt
        })