"""
Przyrostowy XGBoost uczony w schemacie test-then-train
oraz jego wariant zamrożony.
"""

from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb


class IncrementalXGBoost:
    """
    Przyrostowy XGBoost oparty na natywnym interfejsie biblioteki (xgb.train, Booster).

    Pierwszy przetwarzany krok czasowy służy wyłącznie do inicjalizacji: budowany jest
    początkowy zespół init_trees drzew, bez predykcji. W każdym kolejnym kroku bieżący
    zespół najpierw wyznacza predykcje, a następnie dokładane jest do niego
    trees_per_step nowych drzew, uczonych wyłącznie na danych tego kroku. Gradienty
    liczone są względem predykcji całego dotychczasowego zespołu, więc nowe drzewa
    korygują jego błędy, a wcześniejsze drzewa pozostają niezmienione. Zespół rośnie
    liniowo z liczbą przetworzonych kroków.

    Args:
        trees_per_step: liczba drzew dokładanych w każdym kroku po inicjalizacji.
        init_trees: liczba drzew budowanych w pierwszym kroku; None oznacza wartość
            równą trees_per_step.
        max_depth: maksymalna głębokość drzewa.
        learning_rate: współczynnik uczenia (wkład pojedynczego drzewa).
        subsample: odsetek obserwacji losowanych do budowy drzewa.
        colsample_bytree: odsetek cech losowanych do budowy drzewa.
        reg_lambda: współczynnik regularyzacji L2 wag w liściach.
        min_child_weight: minimalna suma hesjanów w węźle potomnym.
        random_state: ziarno losowości; ziarno uczenia w kroku t wynosi
            random_state * 1000 + t.
        time_col: nazwa kolumny z numerem kroku czasowego; nie jest cechą modelu.
        drop_cols: pozostałe kolumny niebędące cechami modelu.
        **xgb_kwargs: dodatkowe parametry przekazywane do xgb.train.

    Raises:
        ValueError: gdy trees_per_step lub init_trees nie są dodatnie albo gdy
            w xgb_kwargs podano funkcję celu inną niż "binary:logistic".
    """
    def __init__(
        self,
        trees_per_step: int = 10,
        init_trees: Optional[int] = None,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 1.0,
        min_child_weight: float = 1.0,
        random_state: int = 1,
        time_col: str = "time_stamp",
        drop_cols: Tuple[str, ...] = ("txId", "time_stamp"),
        **xgb_kwargs: Any,
    ) -> None:
        if trees_per_step <= 0:
            raise ValueError("Parametr trees_per_step musi być większy od 0.")

        resolved_init_trees = init_trees if init_trees is not None else trees_per_step
        if resolved_init_trees <= 0:
            raise ValueError("Parametr init_trees musi być większy od 0.")

        if "objective" in xgb_kwargs and xgb_kwargs["objective"] != "binary:logistic":
            raise ValueError(
                "IncrementalXGBoost wymaga objective='binary:logistic' do predykcji prawdopodobieństw."
            )

        self.trees_per_step = trees_per_step
        self.init_trees = resolved_init_trees
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.random_state = random_state
        self.time_col = time_col
        self.drop_cols = drop_cols
        self.xgb_kwargs = xgb_kwargs

        self.booster_: Optional[xgb.Booster] = None
        self.feature_cols_: Optional[List[str]] = None
        self.is_fitted_: bool = False
        self.last_step_: Optional[int] = None

    def _get_xgb_params(self) -> Dict[str, Any]:
        """
        Zwraca słownik parametrów dla xgb.train.

        Zawiera logistyczną funkcję celu, histogramową metodę budowy drzew i uczenie
        w jednym wątku, zgodnie z wsadowym XGBoostem. Parametry z xgb_kwargs nadpisują
        wartości domyślne.

        Returns:
            Słownik parametrów XGBoosta (bez ziarna, ustawianego osobno w każdym kroku).
        """
        params: Dict[str, Any] = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "lambda": self.reg_lambda,
            "min_child_weight": self.min_child_weight,
            "nthread": 1,
        }
        params.update(self.xgb_kwargs)
        return params

    def copy(self) -> "IncrementalXGBoost":
        """
        Zwraca niezależną kopię modelu wraz z zespołem drzew, listą cech i numerem
        ostatniego kroku. Obiekt Booster jest kopiowany, więc dalsze uczenie kopii
        nie zmienia oryginału.
        """
        cloned = IncrementalXGBoost(
            trees_per_step=self.trees_per_step,
            init_trees=self.init_trees,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            min_child_weight=self.min_child_weight,
            random_state=self.random_state,
            time_col=self.time_col,
            drop_cols=self.drop_cols,
            **self.xgb_kwargs,
        )
        cloned.feature_cols_ = (
            list(self.feature_cols_) if self.feature_cols_ is not None else None
        )
        cloned.is_fitted_ = self.is_fitted_
        cloned.last_step_ = self.last_step_
        cloned.booster_ = self.booster_.copy() if self.booster_ is not None else None
        return cloned

    def _validate_inputs(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Sprawdza zgodność indeksów X i y oraz obecność kolumny kroku czasowego.

        Args:
            X: ramka danych z cechami i kolumną kroku czasowego.
            y: etykiety (1 - nielegalna, 0 - legalna).

        Raises:
            ValueError: gdy indeksy X i y się różnią.
            KeyError: gdy w X brakuje kolumny time_col.
        """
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
        Przetwarza kroki czasowe zawarte w X w schemacie test-then-train.

        Kroki przetwarzane są w kolejności rosnącej. Przed uczeniem w każdym kroku
        ustawiane jest ziarno random_state * 1000 + t, dzięki czemu przy podpróbkowaniu
        kolejne kroki nie losują tych samych podzbiorów obserwacji i cech. Lista cech
        ustalana jest przy pierwszym wywołaniu. Metodę można wywoływać wielokrotnie dla
        kolejnych przedziałów kroków; kontynuacja zaczyna się od stanu po ostatnim
        przetworzonym kroku.

        Args:
            X: ramka danych z cechami i kolumną kroku czasowego.
            y: etykiety (1 - nielegalna, 0 - legalna) o tym samym indeksie co X.

        Returns:
            Krotka (etykiety, prawdopodobieństwa klasy nielegalnej, kroki czasowe
            predykcji) dla wszystkich przewidzianych kroków; dla pustego X
            puste tablice.

        Raises:
            ValueError: gdy indeksy X i y się różnią lub gdy najwcześniejszy krok w X
                nie jest późniejszy od ostatniego przetworzonego kroku.
            KeyError: gdy w X brakuje kolumny time_col.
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

        base_params = self._get_xgb_params()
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
                    f"({np.unique(y_step).tolist()}). Aktualizacja może przesunąć bias boostera.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            step_params = {
                **base_params,
                "seed": self.random_state * 1000 + int(current_step),
            }
            dstep = xgb.DMatrix(X_step, feature_names=self.feature_cols_)

            if not self.is_fitted_:
                dstep.set_label(y_step)
                self.booster_ = xgb.train(
                    params=step_params,
                    dtrain=dstep,
                    num_boost_round=self.init_trees,
                )
                self.is_fitted_ = True
            else:
                assert self.booster_ is not None
                proba_illicit = self.booster_.predict(dstep)
                y_true.extend(y_step)
                y_proba.extend(proba_illicit)
                eval_steps.extend([int(current_step)] * len(y_step))

                dstep.set_label(y_step)
                self.booster_ = xgb.train(
                    params=step_params,
                    dtrain=dstep,
                    num_boost_round=self.trees_per_step,
                    xgb_model=self.booster_,
                )

            self.last_step_ = int(current_step)

        return np.array(y_true), np.array(y_proba), np.array(eval_steps)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Wyznacza prawdopodobieństwa klas bez dokładania nowych drzew.

        Służy do oceny wariantu zamrożonego: predykcje wyznacza bieżący zespół drzew,
        a stan modelu się nie zmienia. Format wyniku jest zgodny z metodą predict_proba
        biblioteki scikit-learn.

        Args:
            X: ramka danych zawierająca co najmniej kolumny cech użyte podczas uczenia.

        Returns:
            Tablica o wymiarach (liczba obserwacji, 2) z prawdopodobieństwami klasy
            legalnej i nielegalnej.

        Raises:
            RuntimeError: gdy model nie został jeszcze wytrenowany.
        """
        if not self.is_fitted_ or self.booster_ is None or self.feature_cols_ is None:
            raise RuntimeError("Model nie został jeszcze wytrenowany.")

        dmat = xgb.DMatrix(
            X[self.feature_cols_].to_numpy(),
            feature_names=self.feature_cols_,
        )
        proba_1 = self.booster_.predict(dmat)
        return np.column_stack([1.0 - proba_1, proba_1])