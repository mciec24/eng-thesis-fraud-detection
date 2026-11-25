from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


class DropColumnsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, cols_to_drop: Optional[Tuple[str, ...]] = ("time_stamp", "txId")):
        self.cols_to_drop = cols_to_drop

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        self.cols_to_drop_ = list(self.cols_to_drop) if self.cols_to_drop is not None else []
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.cols_to_drop_, errors="ignore")


def create_logistic_regression_pipeline(random_seed: int = 1) -> Pipeline:
    """Wsadowa Regresja Logistyczna (L-BFGS) bez wag klas — spójna z wariantem Incremental."""
    return Pipeline([
        ("dropper", DropColumnsTransformer()),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight=None,
            max_iter=2000,
            solver="lbfgs",
            random_state=random_seed,
            n_jobs=1,
        )),
    ])


def create_xgboost_pipeline(
    scale_pos_weight: float = 1.0,
    random_seed: int = 1,
) -> Pipeline:
    """Wsadowy XGBoost (hist, base_score=0.5) — spójny algorytmicznie z IncrementalXGBoost."""
    return Pipeline([
        ("dropper", DropColumnsTransformer()),
        ("model", XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_lambda=1.0,
            min_child_weight=1.0,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            random_state=random_seed,
            n_jobs=1,
        )),
    ])


def get_temporal_cv_splits(
    X: pd.DataFrame,
    n_splits: int = 4,
    val_splits_steps: Optional[List[int]] = None,
) -> List[Tuple[np.ndarray, ...]]:
    """Dzieli zbiór chronologicznie na (train_idx, val1_idx, val2_idx, ...)."""
    if "time_stamp" not in X.columns:
        raise KeyError("Brak kolumny czasu 'time_stamp' w X.")

    if val_splits_steps is None:
        val_splits_steps = [3, 3]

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