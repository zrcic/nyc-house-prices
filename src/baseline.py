"""The baseline from 03-baseline: predict the median price of the house's neighborhood."""

import pandas as pd

MIN_SALES = 5  # neighborhoods with fewer train houses use the borough median


def neighborhood_median(train: pd.DataFrame, houses: pd.DataFrame) -> pd.Series:
    """Predicted price for every row of `houses`, learned from `train`."""
    by_neighborhood = train.groupby(["borough_name", "neighborhood"])["sale_price"].agg(["median", "size"])
    by_neighborhood = by_neighborhood[by_neighborhood["size"] >= MIN_SALES]["median"]
    by_borough = train.groupby("borough_name")["sale_price"].median()

    keys = pd.MultiIndex.from_frame(houses[["borough_name", "neighborhood"]])
    predicted = pd.Series(by_neighborhood.reindex(keys).to_numpy(), index=houses.index)
    return predicted.fillna(houses["borough_name"].map(by_borough))
