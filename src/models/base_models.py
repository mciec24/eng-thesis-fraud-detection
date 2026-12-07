from typing import Optional, Tuple

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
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
