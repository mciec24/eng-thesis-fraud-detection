from typing import Callable, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

EstimatorOrFactory = Union[
    BaseEstimator, Callable[[pd.DataFrame, pd.Series], BaseEstimator]
]


def retrain_predict_steps(
    estimator: EstimatorOrFactory,
    X_history: pd.DataFrame,
    y_history: pd.Series,
    X_stream: pd.DataFrame,
    y_stream: pd.Series,
    time_col: str = "time_stamp",
    window_size: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Wariant wsadowy z ponownym trenowaniem po każdym kroku (batch retraining).

    Dla każdego kroku t ze strumienia (X_stream) w kolejności chronologicznej:
      1. nowy, niewytrenowany model jest trenowany OD ZERA na wszystkich krokach < t
         (historia + wcześniejsze kroki strumienia),
      2. model przewiduje krok t,
      3. dopiero potem etykiety kroku t trafiają do historii.
    Model ma więc dokładnie tę samą informację co wariant Online (test-then-train),
    różni się wyłącznie paradygmatem uczenia.

    Parametry:
      estimator   - niewytrenowany estymator sklearn (klonowany przed każdym fitem) albo
                    fabryka f(X_fit, y_fit) -> estymator, np. dla XGBoost, gdzie
                    scale_pos_weight trzeba przeliczyć na danych z danego okna.
      window_size - None = okno rosnące (expanding window, wszystkie kroki < t);
                    k = okno przesuwne (tylko kroki t-k .. t-1).

    Zwraca (y_true, y_proba, eval_steps) w tym samym formacie co
    IncrementalLogReg.fit_predict_steps.
    """
    if not X_history.index.equals(y_history.index):
        raise ValueError("X_history i y_history muszą mieć identyczne indeksy.")
    if not X_stream.index.equals(y_stream.index):
        raise ValueError("X_stream i y_stream muszą mieć identyczne indeksy.")
    if time_col not in X_history.columns or time_col not in X_stream.columns:
        raise KeyError(f"Brak kolumny czasu '{time_col}'.")
    if window_size is not None and window_size <= 0:
        raise ValueError("window_size musi być dodatni albo None.")

    stream_steps = sorted(X_stream[time_col].unique())
    if not stream_steps:
        return np.array([]), np.array([]), np.array([])
    if stream_steps[0] <= X_history[time_col].max():
        raise ValueError(
            f"Naruszenie chronologii: strumień zaczyna się od kroku {stream_steps[0]}, "
            f"a historia kończy na kroku {X_history[time_col].max()}."
        )

    # ignore_index: X_train i X_test mają niezależne RangeIndex (duplikaty etykiet po concat)
    X_all = pd.concat([X_history, X_stream], ignore_index=True)
    y_all = pd.concat([y_history, y_stream], ignore_index=True)
    steps_all = X_all[time_col].to_numpy()

    y_true, y_proba, eval_steps = [], [], []

    for current_step in stream_steps:
        fit_mask = steps_all < current_step
        if window_size is not None:
            fit_mask &= steps_all >= current_step - window_size
        pred_mask = steps_all == current_step

        X_fit, y_fit = X_all.loc[fit_mask], y_all.loc[fit_mask]
        if y_fit.nunique() < 2:
            raise ValueError(
                f"Dane treningowe dla kroku {int(current_step)} zawierają tylko jedną klasę."
            )

        if isinstance(estimator, BaseEstimator):
            model = clone(estimator)
        else:
            model = estimator(X_fit, y_fit)
        model.fit(X_fit, y_fit)

        proba = model.predict_proba(X_all.loc[pred_mask])[:, 1]
        y_step = y_all.loc[pred_mask].to_numpy()

        y_true.extend(y_step)
        y_proba.extend(proba)
        eval_steps.extend([int(current_step)] * len(y_step))

        if verbose:
            fit_steps = np.unique(steps_all[fit_mask])
            print(
                f"[Retrain] krok {int(current_step)}: fit na krokach "
                f"{int(fit_steps.min())}-{int(fit_steps.max())} "
                f"(n={int(fit_mask.sum())}), predykcja n={len(y_step)}"
            )

    return np.array(y_true), np.array(y_proba), np.array(eval_steps)