from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone


def get_temporal_oof_predictions(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: List[Tuple[np.ndarray, ...]],
) -> Tuple[pd.Series, pd.Series]:
    """
    Generuje nieskrzywione predykcje Out-Of-Fold (OOF) na ostatnim podzbiorze walidacyjnym
    każdego foldu (`fold[-1]`), po treningu na wszystkich wcześniejszych częściach (`fold[:-1]`).
    Działa uniwersalnie dla podziałów 3-częściowych (LR) oraz 4-częściowych (XGBoost).
    """
    oof_y_true_list: List[pd.Series] = []
    oof_y_proba_list: List[pd.Series] = []

    for fold in cv_splits:
        combined_train_idx = np.concatenate(fold[:-1])
        val_oof_idx = fold[-1]

        X_train_f, y_train_f = X.iloc[combined_train_idx], y.iloc[combined_train_idx]
        X_val_f, y_val_f = X.iloc[val_oof_idx], y.iloc[val_oof_idx]

        model = clone(estimator)
        model.fit(X_train_f, y_train_f)

        probas = pd.Series(model.predict_proba(X_val_f)[:, 1], index=X_val_f.index)
        oof_y_true_list.append(y_val_f)
        oof_y_proba_list.append(probas)

    return pd.concat(oof_y_true_list), pd.concat(oof_y_proba_list)