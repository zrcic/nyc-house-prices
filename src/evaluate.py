"""Measure how far predicted prices are from the real sale prices.

All models are scored with `score()`, so the numbers are comparable.
"""

import numpy as np
import pandas as pd


def score(actual: pd.Series, predicted: pd.Series) -> dict:
    """Error metrics in dollars and percent. Both inputs are prices in dollars."""
    pct_error = (predicted - actual).abs() / actual
    return {
        "median % error": pct_error.median(),
        "within 10%": (pct_error <= 0.10).mean(),
        "within 20%": (pct_error <= 0.20).mean(),
        "median $ error": (predicted - actual).abs().median(),
    }


def score_table(results: dict[str, dict]):
    """Show several `score()` results as one formatted table, one row per model."""
    table = pd.DataFrame(results).T
    return table.style.format({
        "median % error": "{:.1%}",
        "within 10%": "{:.0%}",
        "within 20%": "{:.0%}",
        "median $ error": "${:,.0f}",
    })


def standard_score(actual: pd.Series, predicted: pd.Series) -> dict:
    """The usual regression metrics: MAE and RMSE in dollars, R² on log(price).

    R² is the share of the differences in log(price) between houses that the predictions explain
    (1 = perfect, 0 = no better than predicting the same price for every house).
    """
    error = predicted - actual
    log_actual, log_predicted = np.log(actual), np.log(predicted)
    return {
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "R² (log price)": 1 - ((log_predicted - log_actual) ** 2).sum() / ((log_actual - log_actual.mean()) ** 2).sum(),
    }


def standard_table(results: dict[str, dict]):
    """Show several `standard_score()` results as one formatted table."""
    table = pd.DataFrame(results).T
    return table.style.format({"MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R² (log price)": "{:.3f}"})
