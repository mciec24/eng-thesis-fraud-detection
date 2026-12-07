"""
Podziały czasowej walidacji krzyżowej z rosnącym oknem uczącym,
wykorzystywane przy strojeniu modeli wsadowych.
"""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def get_temporal_cv_splits(
    X: pd.DataFrame,
    n_splits: int = 4,
    val_splits_steps: Optional[List[int]] = None,
) -> List[Tuple[np.ndarray, ...]]:
    """
    Dzieli dane na podziały czasowej walidacji krzyżowej według kroków czasowych.

    Podział wykonywany jest na unikalnych krokach czasowych, a nie na pojedynczych
    transakcjach, dzięki czemu transakcje z jednego kroku nigdy nie trafiają
    jednocześnie do części uczącej i walidacyjnej. Każdy podział składa się z bloku
    walidacyjnego o długości sum(val_splits_steps) kroków i wszystkich kroków go
    poprzedzających jako części uczącej (okno rosnące). Dla kroków 1-28 i ustawień
    domyślnych powstają podziały 1-16 -> 17-19, 1-19 -> 20-22, 1-22 -> 23-25
    oraz 1-25 -> 26-28.

    Args:
        X: ramka danych z kolumną time_stamp.
        n_splits: liczba podziałów.
        val_splits_steps: długości (w krokach) kolejnych części bloku walidacyjnego;
            None oznacza jedną część o długości 3 kroków.

    Returns:
        Lista krotek (indeksy uczące, indeksy walidacyjne części 1, ...), po jednej
        na podział. Indeksy są pozycyjne, tzn. odnoszą się do kolejnych wierszy X.

    Raises:
        KeyError: gdy w X brakuje kolumny time_stamp.
        ValueError: gdy któraś z części podziału jest pusta.
    """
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