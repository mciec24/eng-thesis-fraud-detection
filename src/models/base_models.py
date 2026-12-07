"""
Wsadowe modele tablicowe: regresja logistyczna i XGBoost.

Oba modele tworzone są jako potoki biblioteki scikit-learn, które przed uczeniem usuwają
kolumny techniczne (txId, time_stamp). Dzięki temu do modeli można przekazywać te same
ramki danych co do wariantów przyrostowych.
"""

from typing import Optional, Tuple

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


class DropColumnsTransformer(BaseEstimator, TransformerMixin):
    """
    Transformator usuwający z ramki danych wskazane kolumny.

    Służy do usunięcia kolumn, które nie są cechami modelu (identyfikator transakcji
    i krok czasowy), jako pierwszy etap potoku. Kolumny nieobecne w danych są pomijane.

    Args:
        cols_to_drop: nazwy kolumn do usunięcia; None oznacza brak usuwanych kolumn.
    """
    def __init__(self, cols_to_drop: Optional[Tuple[str, ...]] = ("time_stamp", "txId")):
        self.cols_to_drop = cols_to_drop

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Zapamiętuje listę kolumn do usunięcia; transformator nie uczy się z danych.

        Args:
            X: ramka danych z cechami.
            y: etykiety, ignorowane (parametr wymagany przez interfejs scikit-learn).

        Returns:
            Ten sam obiekt transformatora.
        """
        self.cols_to_drop_ = list(self.cols_to_drop) if self.cols_to_drop is not None else []
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Usuwa z ramki danych kolumny zapamiętane w metodzie fit.

        Args:
            X: ramka danych z cechami.

        Returns:
            Ramka danych bez usuniętych kolumn.
        """
        return X.drop(columns=self.cols_to_drop_, errors="ignore")


def create_logistic_regression_pipeline(random_seed: int = 1) -> Pipeline:
    """
    Tworzy potok wsadowej regresji logistycznej.

    Potok składa się z usunięcia kolumn technicznych, standaryzacji cech i regresji
    logistycznej z regularyzacją L2, optymalizowanej algorytmem L-BFGS, bez ważenia
    klas - tak jak w wariancie przyrostowym. Domyślnie C = 1; wartość wybrana podczas
    strojenia ustawiana jest parametrem model__C.

    Args:
        random_seed: ziarno losowości przekazywane do estymatora.

    Returns:
        Niewytrenowany potok scikit-learn.
    """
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
    """
    Tworzy potok wsadowego XGBoosta.

    Potok składa się z usunięcia kolumn technicznych i klasyfikatora XGBoost
    z histogramową metodą budowy drzew, uczonego w jednym wątku. Domyślne wartości
    hiperparametrów odpowiadają modelowi bazowemu; wartości wybrane podczas strojenia
    ustawiane są parametrami z przedrostkiem model__. Ustawienia są zgodne
    z przyrostowym XGBoostem.

    Args:
        scale_pos_weight: waga klasy pozytywnej; wartość 1 oznacza brak ważenia klas.
        random_seed: ziarno losowości przekazywane do estymatora.

    Returns:
        Niewytrenowany potok scikit-learn.
    """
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
