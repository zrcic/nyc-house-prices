# Neural network vs XGBoost on New York house prices

Predicting the sale price of New York City houses with a PyTorch neural network and with XGBoost, then enriching the data with locations, subway stations and nearby sale prices.

Data: 12 months of NYC property sales (November 2025 to October 2026). After cleaning, 17,650 one-, two- and three-family houses.

## Results

Median error on the test houses (2,636 houses no model learned from):

| Model | Median % error | Within 10% | Within 20% |
|---|---|---|---|
| Baseline: median price of the neighborhood | 19.9% | 28% | 50% |
| Neural network (average of 5 runs) | 13.7% | 38% | 67% |
| Neural network + location (average of 5 runs) | 13.2% | 39% | 68% |
| XGBoost | 13.5% | 40% | 67% |
| XGBoost + location | 13.3% | 40% | 67% |

![House sales in New York City, colored by price per sq ft](charts/location-map.png)

## Notebooks

| Notebook | What it does |
|---|---|
| `01-explore` | the raw data: $0 transfers, missing sizes, package sales, outliers |
| `02-clean` | applies the cleaning rules from `src/clean.py` |
| `03-baseline` | train/validation/test split, error metrics, neighborhood-median baseline |
| `04-neural-network` | PyTorch network: 404 inputs → 64 → 32 → 1 |
| `05-xgboost` | XGBoost with early stopping, input importance |
| `06-location` | coordinates (PLUTO), distance to Midtown and the subway, nearby prices; both models retrained |
| `07-compare` | final scores on the test houses, five network runs, bootstrap, error map |
| `08-location-value` | one typical house placed in every neighborhood: what is location worth? |

Reusable code is in `src/`: loading, cleaning, the split, metrics, location features and both models.

## Data

All sources are public. Put the files in `data/raw/`.

- **NYC Rolling Sales** (NYC Department of Finance), one Excel file per borough, named `rollingsales_manhattan.xlsx`, `rollingsales_bronx.xlsx`, `rollingsales_brooklyn.xlsx`, `rollingsales_queens.xlsx` and `rollingsales_statenisland.xlsx`:
  https://www.nyc.gov/site/finance/property/property-rolling-sales-data.page
  The page always shows the most recent 12 months, so a new download gives different numbers.
- **PLUTO** lot coordinates (NYC Department of City Planning), saved as `pluto_coordinates.csv`:
  `https://data.cityofnewyork.us/resource/64uk-42ks.csv?$select=borocode,block,lot,latitude,longitude&$order=borocode,block,lot&$limit=300000&$offset=0`
  (repeat with offset 300000 and 600000, and append the rows)
- **MTA subway stations**, saved as `subway_stations.csv`:
  `https://data.ny.gov/resource/39hk-dx4f.csv?$select=gtfs_stop_id,stop_name,borough,gtfs_latitude,gtfs_longitude&$limit=1000`
- **Borough boundaries** (NYC Department of City Planning), for the map background, saved as `borough_boundaries.geojson`:
  `https://data.cityofnewyork.us/resource/gthc-hcne.geojson`

## Setup

Python 3.12 (pinned in `mise.toml`):

```
mise install
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order. `02-clean` writes `data/processed/houses.csv`, which the later notebooks read.

On macOS, PyTorch and XGBoost each ship their own OpenMP library, and using both with several threads in one process can crash. `src/models.py` runs both on one thread to avoid it.
