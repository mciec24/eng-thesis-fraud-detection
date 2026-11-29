from copy import deepcopy
from typing import Any, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


class IncrementalLogReg:
    def __init__(
        self,
        alpha: float = 1e-4,
        learning_rate: str = "constant",
        eta0: float = 0.01,
        penalty: str = "l2",
        epochs_per_step: int = 1,
        random_state: int = 1,
        time_col: str = "time_stamp",
        drop_cols: Tuple[str, ...] = ("txId", "time_stamp"),
        **sgd_kwargs: Any,
    ) -> None:
        if "loss" in sgd_kwargs and sgd_kwargs["loss"] != "log_loss":
            raise ValueError(
                "IncrementalLogReg wymaga loss='log_loss' do predykcji prawdopodobieństw."
            )

        if epochs_per_step <= 0:
            raise ValueError("Parametr epochs_per_step musi być większy od 0.")

        self.epochs_per_step = epochs_per_step
        self.time_col = time_col
        self.drop_cols = drop_cols
        self.scaler = StandardScaler()
        self.model = SGDClassifier(
            loss="log_loss",
            penalty=penalty,
            alpha=alpha,
            learning_rate=learning_rate,
            eta0=eta0,
            random_state=np.random.RandomState(random_state),
            **sgd_kwargs,
        )

        self._classes = np.array([0, 1])
        self.feature_cols_: Optional[List[str]] = None
        self.is_fitted_: bool = False
        self.last_step_: Optional[int] = None

    def copy(self) -> "IncrementalLogReg":
        """Zwraca niezależną kopię wraz z wytrenowanymi wagami i stanem skalera."""
        return deepcopy(self)

    def _validate_inputs(self, X: pd.DataFrame, y: pd.Series) -> None:
        if not X.index.equals(y.index):
            raise ValueError("X i y muszą mieć identyczne indeksy.")
        if self.time_col not in X.columns:
            raise KeyError(f"Brak kolumny czasu '{self.time_col}' w X.")

    def fit_predict_steps(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Przechodzi chronologicznie po krokach czasowych w schemacie test-then-train:
        - Przy pierwszym wywołaniu (niewytrenowany model): pierwszy krok służy tylko do inicjalizacji.
        - Przy kolejnych krokach (oraz przy kontynuacji na X_test): najpierw predykcja, potem partial_fit.
        """
        self._validate_inputs(X, y)

        if self.feature_cols_ is None:
            excluded = set(self.drop_cols) | {self.time_col}
            self.feature_cols_ = [c for c in X.columns if c not in excluded]

        steps = sorted(X[self.time_col].unique())
        if not steps:
            return np.array([]), np.array([]), np.array([])

        if self.last_step_ is not None and steps[0] <= self.last_step_:
            raise ValueError(
                f"Naruszenie chronologii: otrzymano krok {steps[0]}, "
                f"podczas gdy model był już trenowany do kroku {self.last_step_}."
            )

        y_true: List[int] = []
        y_proba: List[float] = []
        eval_steps: List[int] = []

        for current_step in steps:
            mask = X[self.time_col] == current_step
            X_step = X.loc[mask, self.feature_cols_].to_numpy()
            y_step = y.loc[mask].to_numpy()

            if len(np.unique(y_step)) < 2:
                warnings.warn(
                    f"Krok {int(current_step)} zawiera tylko jedną klasę etykiet "
                    f"({np.unique(y_step).tolist()}). Aktualizacja może przesunąć bias modelu.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            if not self.is_fitted_:
                self.scaler.partial_fit(X_step)
                X_scaled = self.scaler.transform(X_step)
                self.model.partial_fit(X_scaled, y_step, classes=self._classes)
                for _ in range(self.epochs_per_step - 1):
                    self.model.partial_fit(X_scaled, y_step)
                self.is_fitted_ = True
            else:
                X_scaled_prev = self.scaler.transform(X_step)
                proba_illicit = self.model.predict_proba(X_scaled_prev)[:, 1]
                y_true.extend(y_step)
                y_proba.extend(proba_illicit)
                eval_steps.extend([int(current_step)] * len(y_step))

                self.scaler.partial_fit(X_step)
                X_scaled_new = self.scaler.transform(X_step)
                for _ in range(self.epochs_per_step):
                    self.model.partial_fit(X_scaled_new, y_step)

            self.last_step_ = int(current_step)

        return np.array(y_true), np.array(y_proba), np.array(eval_steps)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Standardowe API sklearn — automatycznie usuwa kolumny, skaluje i przewiduje (tryb zamrożony)."""
        if not self.is_fitted_ or self.feature_cols_ is None:
            raise RuntimeError("Model nie został jeszcze wytrenowany.")
        X_scaled = self.scaler.transform(X[self.feature_cols_].to_numpy())
        return self.model.predict_proba(X_scaled)