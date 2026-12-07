"""Load the NYC Rolling Sales Excel files into one pandas DataFrame."""

from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

BOROUGHS = {
    "manhattan": "Manhattan",
    "bronx": "Bronx",
    "brooklyn": "Brooklyn",
    "queens": "Queens",
    "statenisland": "Staten Island",
}


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Read all 5 borough files and stack them into one table.

    Each file has 4 lines of notes above the real header, so we skip them.
    Column names are turned into snake_case, e.g. "SALE PRICE" -> "sale_price".
    """
    frames = []
    for key, name in BOROUGHS.items():
        df = pd.read_excel(raw_dir / f"rollingsales_{key}.xlsx", skiprows=4)
        df["borough_name"] = name
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    return df
