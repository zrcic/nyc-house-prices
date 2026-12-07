"""Turn the raw Rolling Sales table into a clean table of house sales for training.

Every rule is a row filter. `clean()` also returns a log of how many rows each
rule removed, so the notebook and the article can show it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

# Rules decided in 01-explore and 02-clean (see article/notes.md for the reasons).
HOUSE_CATEGORIES = ("01", "02", "03")  # one-, two- and three-family homes
MIN_PRICE = 100_000                    # below this: non-market transfers
MIN_SHARE_OF_NEIGHBORHOOD = 0.4        # price per sq ft below 40% of the neighborhood median: not a market sale

FEATURES = [
    "gross_square_feet",
    "land_square_feet",
    "year_built",
    "sale_month",
    "borough_name",
    "neighborhood",
    "zip_code",
    "building_class_category",
]
TARGET = "log_price"


def mark_package_sales(df: pd.DataFrame) -> pd.Series:
    """True for rows that are part of a sale of several properties at once.

    In a package sale the total price is written on every property in the deal,
    so the price of one row says nothing about that one house. We recognise them
    as rows on the same block, sold on the same day, for the same price.
    Run this on the full raw table, so a house sold together with, say, a
    garage or a vacant lot is caught too.
    """
    keys = ["borough", "block", "sale_date", "sale_price"]
    real = df["sale_price"] > 0
    size = df[real].groupby(keys)["sale_price"].transform("size")
    return (size > 1).reindex(df.index, fill_value=False)


def share_of_neighborhood_price(df: pd.DataFrame) -> pd.Series:
    """Price per sq ft of each sale, as a share of the median in its neighborhood.

    1.0 is a typical price for the neighborhood, 0.4 is 40% of it. The median
    is taken over the rows passed in, so call it on the houses being cleaned.
    """
    price_per_sqft = df["sale_price"] / df["gross_square_feet"]
    median = price_per_sqft.groupby([df["borough_name"], df["neighborhood"]]).transform("median")
    return price_per_sqft / median


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all rules. Returns (houses, log), where log has one row per rule."""
    df = raw.copy()
    df["package_sale"] = mark_package_sales(df)

    rules = [
        ("one-, two- or three-family home",
         lambda d: d["building_class_category"].str[:2].isin(HOUSE_CATEGORIES)),
        (f"price at least ${MIN_PRICE:,}",
         lambda d: d["sale_price"] >= MIN_PRICE),
        ("size known",
         lambda d: d["gross_square_feet"].fillna(0) > 0),
        ("year built known",
         lambda d: d["year_built"].fillna(0) > 0),
        ("not part of a package sale",
         lambda d: ~d["package_sale"]),
        (f"price per sq ft at least {MIN_SHARE_OF_NEIGHBORHOOD:.0%} of the neighborhood median",
         lambda d: share_of_neighborhood_price(d) >= MIN_SHARE_OF_NEIGHBORHOOD),
    ]

    log = [{"rule": "raw data", "removed": 0, "remaining": len(df)}]
    for name, keep in rules:
        before = len(df)
        df = df[keep(df)]
        log.append({"rule": name, "removed": before - len(df), "remaining": len(df)})

    return add_features(df), pd.DataFrame(log)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the model columns and add the derived ones."""
    out = pd.DataFrame(index=df.index)
    out["address"] = df["address"]  # not a feature, only to look rows up later
    # borough, block and lot identify the tax lot; used to join coordinates (not a feature)
    out["bbl"] = df["borough"] * 1_000_000_000 + df["block"] * 10_000 + df["lot"]
    out["sale_date"] = df["sale_date"]

    for col in ["gross_square_feet", "land_square_feet", "year_built"]:
        out[col] = df[col].astype("Int64")  # whole numbers

    # Months since the first month in the data: prices rose over the year.
    start = df["sale_date"].min().to_period("M")
    out["sale_month"] = (df["sale_date"].dt.to_period("M") - start).apply(lambda m: m.n)

    out["borough_name"] = df["borough_name"]
    out["neighborhood"] = df["neighborhood"].str.strip()
    out["zip_code"] = df["zip_code"].astype("Int64").astype(str)
    out["building_class_category"] = df["building_class_category"].str.strip()

    out["sale_price"] = df["sale_price"]
    out[TARGET] = np.log(df["sale_price"])
    return out.reset_index(drop=True)


def save(houses: pd.DataFrame, path: Path = PROCESSED_DIR / "houses.csv") -> Path:
    houses.to_csv(path, index=False)
    return path


def load_clean(path: Path = PROCESSED_DIR / "houses.csv") -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["sale_date"], dtype={"zip_code": str})
