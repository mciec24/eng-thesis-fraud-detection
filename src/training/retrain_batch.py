"""
Wariant wsadowy z ponownym trenowaniem przed każdym krokiem czasowym,
wspólny dla modeli tablicowych (regresji logistycznej i XGBoosta).
"""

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
    Wyznacza predykcje kroków modelami trenowanymi od początku przed każdym krokiem.

    Dla każdego kroku t z X_stream, w kolejności rosnącej, nowy model uczony jest od
    początku na wszystkich wcześniejszych krokach (historii i już przetworzonych krokach
    strumienia), a następnie wyznacza predykcje dla kroku t. Etykiety kroku t trafiają
    do danych uczących dopiero przed kolejnym krokiem. Model ma więc dostęp do tych
    samych etykiet co wariant przyrostowy z aktualizacją (test-then-train) i różni się
    od niego wyłącznie paradygmatem uczenia.

    Args:
        estimator: niewytrenowany estymator scikit-learn, klonowany przed każdym
            uczeniem, albo funkcja f(X_fit, y_fit) zwracająca estymator, gdy jego
            ustawienia mają zależeć od danych uczących.
        X_history: cechy kroków poprzedzających strumień.
        y_history: etykiety kroków poprzedzających strumień.
        X_stream: cechy kroków, dla których wyznaczane są predykcje.
        y_stream: etykiety kroków, dla których wyznaczane są predykcje.
        time_col: nazwa kolumny z numerem kroku czasowego.
        window_size: None oznacza okno rosnące (wszystkie kroki przed t); liczba k -
            okno przesuwne obejmujące kroki od t-k do t-1.
        verbose: czy wypisywać zakres kroków uczących dla każdego kroku.

    Returns:
        Krotka (etykiety, prawdopodobieństwa klasy nielegalnej, kroki czasowe
        predykcji) w tym samym formacie co fit_predict_steps modeli przyrostowych;
        dla pustego X_stream puste tablice.

    Raises:
        ValueError: gdy indeksy cech i etykiet się różnią, window_size nie jest
            dodatnie, strumień nie zaczyna się po ostatnim kroku historii albo dane
            uczące dla któregoś kroku zawierają tylko jedną klasę.
        KeyError: gdy w danych brakuje kolumny time_col.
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