"""Split the clean houses into train, validation and test sets.

Every notebook calls `split()` on the same `houses.csv`, so every model sees
exactly the same rows in each set.

- train:      the model learns from these
- validation: compare models and tune settings
- test:       final score, used once at the very end
"""

import numpy as np
import pandas as pd

SEED = 42
VALIDATION_SHARE = 0.15
TEST_SHARE = 0.15


def split(houses: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Return a Series with "train", "validation" or "test" for every row."""
    rng = np.random.default_rng(seed)
    r = rng.random(len(houses))
    labels = np.where(r < TEST_SHARE, "test",
             np.where(r < TEST_SHARE + VALIDATION_SHARE, "validation", "train"))
    return pd.Series(labels, index=houses.index, name="split")
