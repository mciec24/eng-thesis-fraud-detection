"""
Przyrostowa sieć GraphSAGE uczona w schemacie test-then-train
oraz jej wariant zamrożony.
"""
import copy
from typing import List, Optional, Tuple
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from models.gnn_models import build_graphsage_model
from training.graph_utils import (
    StepCache,
    get_step_subgraph,
    predict_range_steps,
    predict_subgraph,
    set_seed,
    train_epochs,
)

class IncrementalGraphSAGE:
    """
    Przyrostowa sieć GraphSAGE.

    Pierwszy przetwarzany krok czasowy służy wyłącznie do inicjalizacji modelu
    (init_epochs epok uczenia, bez predykcji). W każdym kolejnym kroku model najpierw
    wyznacza predykcje dla wierzchołków o znanej etykiecie, a następnie jest douczany
    przez epochs_per_step epok na podgrafie tego kroku. Optymalizator Adam nie jest
    tworzony od nowa, więc jego stan przechodzi między krokami.

    Args:
        in_channels: liczba cech wejściowych wierzchołka.
        arch_name: nazwa architektury ("2-Layer-Base" lub "3-Layer-Residual").
        hidden_channels: rozmiar reprezentacji ukrytej.
        out_channels: liczba klas.
        dropout: prawdopodobieństwo wyzerowania elementu reprezentacji podczas uczenia.
        aggr: funkcja agregacji informacji od sąsiadów ("mean" lub "max").
        lr: współczynnik uczenia optymalizatora Adam.
        weight_decay: współczynnik regularyzacji L2 wag.
        epochs_per_step: liczba epok douczania w każdym kroku po inicjalizacji.
        init_epochs: liczba epok uczenia w pierwszym kroku; None oznacza
            wartość równą epochs_per_step.
        random_state: ziarno losowości; ziarno uczenia w kroku t wynosi
            random_state * 1000 + t.
        device: urządzenie obliczeń; None oznacza kartę graficzną, jeśli jest
            dostępna, a w przeciwnym razie procesor.
        _reset_seed: czy ustawić ziarno przed utworzeniem sieci (parametr wewnętrzny,
            wyłączany przy kopiowaniu modelu).

    Raises:
        ValueError: gdy epochs_per_step lub init_epochs nie są dodatnie.
    """
    def __init__(
        self,
        in_channels: int,
        arch_name: str = "2-Layer-Base",
        hidden_channels: int = 64,
        out_channels: int = 2,
        dropout: float = 0.5,
        aggr: str = "mean",
        lr: float = 1e-3,
        weight_decay: float = 5e-4,
        epochs_per_step: int = 5,
        init_epochs: Optional[int] = None,
        random_state: int = 1,
        device: Optional[str] = None,
        _reset_seed: bool = True,
    ) -> None:
        if epochs_per_step <= 0:
            raise ValueError("Parametr epochs_per_step musi być większy od 0.")
        resolved_init = init_epochs if init_epochs is not None else epochs_per_step
        if resolved_init <= 0:
            raise ValueError("Parametr init_epochs musi być większy od 0.")

        self.in_channels = in_channels
        self.arch_name = arch_name
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.aggr = aggr
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs_per_step = epochs_per_step
        self.init_epochs = resolved_init
        self.random_state = random_state
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if _reset_seed:
            set_seed(self.random_state)

        self.model = build_graphsage_model(
            arch_name=self.arch_name,
            in_channels=self.in_channels,
            hidden_channels=self.hidden_channels,
            out_channels=self.out_channels,
            dropout=self.dropout,
            aggr=self.aggr,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.criterion = nn.CrossEntropyLoss()

        self.is_fitted_: bool = False
        self.last_step_: Optional[int] = None

    def copy(self) -> "IncrementalGraphSAGE":
        """
        Zwraca niezależną kopię modelu wraz z wagami, stanem optymalizatora
        i numerem ostatniego kroku. Nie zmienia stanu globalnego generatora
        liczb losowych.

        Returns:
            Nowy obiekt IncrementalGraphSAGE w tym samym stanie co oryginał.
        """
        cloned = IncrementalGraphSAGE(
            in_channels=self.in_channels,
            arch_name=self.arch_name,
            hidden_channels=self.hidden_channels,
            out_channels=self.out_channels,
            dropout=self.dropout,
            aggr=self.aggr,
            lr=self.lr,
            weight_decay=self.weight_decay,
            epochs_per_step=self.epochs_per_step,
            init_epochs=self.init_epochs,
            random_state=self.random_state,
            device=str(self.device),
            _reset_seed=False,
        )
        cloned.model.load_state_dict(copy.deepcopy(self.model.state_dict()))
        cloned.optimizer.load_state_dict(copy.deepcopy(self.optimizer.state_dict()))
        cloned.is_fitted_ = self.is_fitted_
        cloned.last_step_ = self.last_step_
        return cloned

    def _train(self, sub, n_epochs: int, step: int) -> None:
        """
        Uczy sieć na podgrafie jednego kroku z ziarnem zależnym od numeru kroku.

        Ustawienie ziarna random_state * 1000 + step przed każdym uczeniem sprawia,
        że losowość w danym kroku nie zależy od liczby wcześniejszych operacji
        losowych, np. od tego, czy wcześniej wykonano predykcje.

        Args:
            sub: podgraf kroku w postaci krotki (x, edge_index, y, labeled_mask).
            n_epochs: liczba epok uczenia.
            step: numer kroku czasowego.
        """
        set_seed(self.random_state * 1000 + step)
        train_epochs(self.model, self.optimizer, self.criterion, sub, n_epochs)

    def fit_predict_steps(
        self,
        data: Data,
        start_step: int,
        end_step: int,
        step_cache: Optional[StepCache] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Przetwarza kroki od start_step do end_step w schemacie test-then-train.

        Metodę można wywoływać wielokrotnie dla kolejnych przedziałów kroków;
        kontynuacja zaczyna się od stanu po ostatnim przetworzonym kroku.

        Args:
            data: pełny graf zbioru Elliptic.
            start_step: pierwszy przetwarzany krok czasowy.
            end_step: ostatni przetwarzany krok czasowy.
            step_cache: słownik podgrafów utworzony przez build_step_subgraphs.

        Returns:
            Krotka (etykiety, prawdopodobieństwa klasy nielegalnej, kroki czasowe
            predykcji) dla wszystkich przewidzianych kroków.

        Raises:
            ValueError: gdy start_step nie jest późniejszy od ostatniego
                przetworzonego kroku.
        """
        if self.last_step_ is not None and start_step <= self.last_step_:
            raise ValueError(
                f"Naruszenie chronologii: otrzymano krok {start_step}, "
                f"podczas gdy model był już trenowany do kroku {self.last_step_}."
            )

        y_true: List[int] = []
        y_proba: List[float] = []
        eval_steps: List[int] = []

        for current_step in range(start_step, end_step + 1):
            sub = get_step_subgraph(data, current_step, self.device, step_cache)
            _, _, y_step, labeled_mask = sub

            if labeled_mask.any() and torch.unique(y_step[labeled_mask]).numel() < 2:
                warnings.warn(
                    f"Krok {current_step} zawiera tylko jedną klasę etykiet. "
                    "Aktualizacja może przesunąć bias modelu.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            if not self.is_fitted_:
                self._train(sub, self.init_epochs, current_step)
                self.is_fitted_ = True
            else:
                if labeled_mask.any():
                    trues, probs = predict_subgraph(self.model, sub)
                    y_true.extend(trues.tolist())
                    y_proba.extend(probs.tolist())
                    eval_steps.extend([current_step] * len(trues))
                self._train(sub, self.epochs_per_step, current_step)

            self.last_step_ = current_step

        return np.array(y_true), np.array(y_proba), np.array(eval_steps)

    def predict_steps_frozen(
        self,
        data: Data,
        start_step: int,
        end_step: int,
        step_cache: Optional[StepCache] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Wyznacza predykcje dla kroków od start_step do end_step bez aktualizacji wag.

        Służy do oceny wariantu zamrożonego: wszystkie kroki przewidywane są modelem
        w jego bieżącym stanie, a stan modelu się nie zmienia.

        Args:
            data: pełny graf zbioru Elliptic.
            start_step: pierwszy przewidywany krok czasowy.
            end_step: ostatni przewidywany krok czasowy.
            step_cache: słownik podgrafów utworzony przez build_step_subgraphs.

        Returns:
            Krotka (etykiety, prawdopodobieństwa klasy nielegalnej, kroki czasowe
            predykcji).

        Raises:
            RuntimeError: gdy model nie został jeszcze wytrenowany.
        """
        if not self.is_fitted_:
            raise RuntimeError("Model nie został jeszcze wytrenowany.")
        return predict_range_steps(
            self.model, data, start_step, end_step, self.device, step_cache=step_cache
        )