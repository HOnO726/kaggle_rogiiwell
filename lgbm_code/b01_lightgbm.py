from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor

# data
folder_path = Path('../data/train_prep/train_prep_delta/')
file_list = list(folder_path.glob('*.csv'))
train_files, val_files = train_test_split(file_list, test_size=0.2, random_state=42)

def load_data(file_paths):
    data = []
    for file in file_paths:
        df = pd.read_csv(str(file), header=0)
        data.append(df)
    return pd.concat(data, axis=0, ignore_index=True)


model = LGBMRegressor(
    objective="regression",
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31
)

def train():
    train_df = load_data(train_files)
    X_train = train_df.drop(columns=['delta_TVT'])
    y_train = train_df['delta_TVT']
    model.fit(X_train, y_train)

def validate():
    val_df = load_data(val_files)
    X_val = val_df.drop(columns=['delta_TVT'])
    y_val = val_df['delta_TVT']
    predictions = model.predict(X_val)
    mse = np.mean((predictions - y_val) ** 2)
    print(f'Validation MSE: {mse}')

if __name__ == "__main__":
    train()
    validate()

