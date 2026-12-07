"""Add the location of every house: coordinates and distances.

Sources (in data/raw/, downloaded from NYC Open Data):
- pluto_coordinates.csv: latitude and longitude of every tax lot in NYC (PLUTO),
  identified by borough, block and lot
- subway_stations.csv: all MTA subway stations with their coordinates
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

MIDTOWN = (40.7484, -73.9857)  # Empire State Building, the center of Midtown Manhattan

NEARBY_SALES = 20  # how many of the nearest train houses form the nearby price

LOCATION_NUMBERS = ["latitude", "longitude", "km_to_midtown", "km_to_subway", "nearby_price_per_sqft"]


def load_lot_coordinates(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    lots = pd.read_csv(raw_dir / "pluto_coordinates.csv")
    lots["bbl"] = lots["borocode"] * 1_000_000_000 + lots["block"] * 10_000 + lots["lot"]
    return lots[["bbl", "latitude", "longitude"]].dropna()


def load_subway_stations(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    stations = pd.read_csv(raw_dir / "subway_stations.csv")
    return stations.rename(columns={"gtfs_latitude": "latitude", "gtfs_longitude": "longitude"})


def km_between(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between points (haversine formula). Works on arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_location(houses: pd.DataFrame) -> pd.DataFrame:
    """Add latitude, longitude, km_to_midtown and km_to_subway.

    Houses whose tax lot has no coordinates get NaN.
    """
    out = houses.merge(load_lot_coordinates(), on="bbl", how="left")
    out.index = houses.index
    return add_distances(out)


def add_distances(places: pd.DataFrame) -> pd.DataFrame:
    """Add km_to_midtown and km_to_subway to rows that have latitude and longitude."""
    out = places.copy()
    out["km_to_midtown"] = km_between(out["latitude"], out["longitude"], *MIDTOWN)

    stations = load_subway_stations()
    # distance from every house to every station (houses × stations), then the smallest per house
    distances = km_between(out["latitude"].to_numpy()[:, None], out["longitude"].to_numpy()[:, None],
                           stations["latitude"].to_numpy()[None, :], stations["longitude"].to_numpy()[None, :])
    out["km_to_subway"] = distances.min(axis=1)
    return out


def add_nearby_price(houses: pd.DataFrame, is_train: pd.Series, k: int = NEARBY_SALES) -> pd.DataFrame:
    """Add nearby_price_per_sqft: the median price per sq ft of the k nearest train houses.

    Only train houses are used as neighbors, so validation and test prices never leak in.
    A train house never counts itself as its own neighbor.
    """
    out = houses.copy()
    train = out[is_train]
    train_price_per_sqft = (train["sale_price"] / train["gross_square_feet"]).to_numpy()
    tree = BallTree(np.radians(train[["latitude", "longitude"]].to_numpy()), metric="haversine")
    _, neighbors = tree.query(np.radians(out[["latitude", "longitude"]].to_numpy()), k=k + 1)

    # position of every train house within `train`, -1 for the other houses
    own_position = np.full(len(out), -1)
    own_position[np.flatnonzero(is_train.to_numpy())] = np.arange(len(train))

    nearby = []
    for row, own in zip(neighbors, own_position):
        others = row[row != own][:k]
        nearby.append(np.median(train_price_per_sqft[others]))
    out["nearby_price_per_sqft"] = nearby
    return out


def draw_boroughs(ax, raw_dir: Path = RAW_DIR) -> None:
    """Draw the five boroughs as a background map (NYC borough boundaries, water areas excluded).

    Plots in longitude/latitude, so the houses can be drawn on the same axes.
    """
    import json

    from matplotlib import patheffects

    features = json.load(open(raw_dir / "borough_boundaries.geojson"))["features"]
    ax.set_facecolor("#dfeaf3")  # water
    for feature in features:
        polygons = feature["geometry"]["coordinates"]
        for polygon in polygons:
            outline = np.array(polygon[0])
            ax.fill(outline[:, 0], outline[:, 1], color="#f4f4f2", edgecolor="#b8b8b8", linewidth=0.6, zorder=0)
        largest = max(polygons, key=lambda p: len(p[0]))
        center = np.array(largest[0]).mean(axis=0)
        ax.annotate(feature["properties"]["boroname"], center, ha="center", fontsize=12, fontweight="bold",
                    color="#333333", xytext=(0, -40) if feature["properties"]["boroname"] == "Manhattan" else (0, 0),
                    textcoords="offset points", zorder=5,
                    path_effects=[patheffects.withStroke(linewidth=3, foreground="white")])
