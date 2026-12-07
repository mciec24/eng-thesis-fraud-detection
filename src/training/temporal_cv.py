from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def get_temporal_cv_splits(
    X: pd.DataFrame,
    n_splits: int = 4,
    val_splits_steps: Optional[List[int]] = None,
) -> List[Tuple[np.ndarray, ...]]:
    """Dzieli zbiór chronologicznie na (train_idx, val1_idx, val2_idx, ...)."""
    if "time_stamp" not in X.columns:
        raise KeyError("Brak kolumny czasu 'time_stamp' w X.")

    if val_splits_steps is None:
        val_splits_steps = [3]

    test_size_steps = sum(val_splits_steps)
    times = np.sort(X["time_stamp"].unique())
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size_steps)

    splits: List[Tuple[np.ndarray, ...]] = []
    for train_t_idx, val_t_idx in tscv.split(times):
        train_times = times[train_t_idx]
        val_times = times[val_t_idx]

        train_idx = np.where(X["time_stamp"].isin(train_times))[0]
        fold_indices = [train_idx]

        current_start = 0
        for split_steps in val_splits_steps:
            current_end = current_start + split_steps
            val_times_part = val_times[current_start:current_end]
            val_idx_part = np.where(X["time_stamp"].isin(val_times_part))[0]
            fold_indices.append(val_idx_part)
            current_start = current_end

        if any(len(idx) == 0 for idx in fold_indices):
            raise ValueError(
                f"Błąd! Przynajmniej jeden ze zbiorów jest pusty. "
                f"Parametry podziału: {val_splits_steps}"
            )

        splits.append(tuple(fold_indices))

    return splits