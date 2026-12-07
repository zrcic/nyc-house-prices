"""The two models from 04-neural-network and 05-xgboost as functions,
so they can be trained again with different inputs (e.g. with location).

Same settings as in the notebooks. Both learn from `train` and return
predicted prices in dollars for `predict`.
"""

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# torch and xgboost each bring their own OpenMP library (libomp). On macOS, running both
# with several threads in one process crashes (segmentation fault). One thread each avoids
# that, and the data is small enough that training stays fast.
torch.set_num_threads(1)


def train_network(train: pd.DataFrame, predict: pd.DataFrame, numbers: list, categories: list,
                  log_numbers: list = (), epochs: int = 30, seed: int = 0) -> pd.Series:
    """Neural network: 64 → 32 → 1, Adam lr 0.0001, batches of 64, MSE on normalized log(price)."""
    torch.manual_seed(seed)
    both = pd.concat([train, predict], keys=["train", "predict"])

    num = both[numbers].astype("float32")
    for column in log_numbers:
        num[column] = np.log(num[column])
    X_df = pd.concat([num, pd.get_dummies(both[categories], dtype="float32")], axis=1)

    X = torch.tensor(X_df.to_numpy().copy(), dtype=torch.float32)
    is_train = np.arange(len(both)) < len(train)
    n = len(numbers)
    X_mean, X_std = X[is_train, :n].mean(axis=0), X[is_train, :n].std(axis=0)
    X[:, :n] = (X[:, :n] - X_mean) / X_std

    y = torch.tensor(train["log_price"].to_numpy().copy(), dtype=torch.float32).reshape((-1, 1))
    y_mean, y_std = y.mean(), y.std()
    y = (y - y_mean) / y_std

    model = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    dataloader = DataLoader(TensorDataset(X[is_train], y), batch_size=64, shuffle=True)

    for _ in range(epochs):
        model.train()
        for X_batch, y_batch in dataloader:
            optimizer.zero_grad()
            loss = loss_fn(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        predicted_log = model(X[~is_train]) * y_std + y_mean
    return pd.Series(torch.exp(predicted_log).squeeze().numpy(), index=predict.index)


def train_xgboost(train: pd.DataFrame, predict: pd.DataFrame, numbers: list, categories: list,
                  stop_on: pd.DataFrame) -> tuple[pd.Series, xgb.XGBRegressor]:
    """XGBoost: max_depth 4, learning_rate 0.05, early stopping on `stop_on` after 100 trees without improvement."""
    all_houses = pd.concat([train, predict, stop_on])

    def inputs(df):
        X = df[numbers + categories].copy()
        for column in categories:
            X[column] = pd.Categorical(X[column], categories=sorted(all_houses[column].unique()))
        return X

    model = xgb.XGBRegressor(max_depth=4, learning_rate=0.05, n_estimators=3000, early_stopping_rounds=100,
                             enable_categorical=True, tree_method="hist", eval_metric="rmse", random_state=0,
                             n_jobs=1)
    model.fit(inputs(train), train["log_price"], eval_set=[(inputs(stop_on), stop_on["log_price"])], verbose=False)
    return pd.Series(np.exp(model.predict(inputs(predict))), index=predict.index), model
