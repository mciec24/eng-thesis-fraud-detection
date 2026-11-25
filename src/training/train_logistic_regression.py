from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from models.base_models import create_logistic_regression_pipeline


def find_best_c_parameter(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: List[Tuple[np.ndarray, ...]],
    random_seed: int = 1,
) -> Tuple[Pipeline, pd.DataFrame]:
    """
    Optymalizuje parametr C wsadowej Regresji Logistycznej w walidacji czasowej
    na krokach 1-28 (średnia makro PR-AUC po 4 blokach: 17-19, 20-22, 23-25, 26-28).
    """
    if not X_train.index.equals(y_train.index):
        raise ValueError("X_train i y_train muszą mieć identyczne indeksy.")

    pipeline = create_logistic_regression_pipeline(random_seed=random_seed)
    param_grid = {"model__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0, 10000000.0, 100000000.0]}

    # Ograniczamy widoczność CV wyłącznie do (train_idx, val_opt_idx)
    cv_for_c = [(fold[0], fold[1]) for fold in cv_splits]

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv_for_c,
        n_jobs=-1,
        refit=False,
        verbose=3,
    )

    grid_search.fit(X_train, y_train)

    best_pipeline = clone(pipeline).set_params(**grid_search.best_params_)

    cv_results = grid_search.cv_results_
    grid_df = (
        pd.DataFrame(
            {
                "C": [p["model__C"] for p in cv_results["params"]],
                "val_pr_auc": cv_results["mean_test_score"],
                "val_pr_auc_std": cv_results["std_test_score"],
            }
        )
        .sort_values(by="val_pr_auc", ascending=False, na_position="last", kind="mergesort")
        .reset_index(drop=True)
    )

    return best_pipeline, grid_df