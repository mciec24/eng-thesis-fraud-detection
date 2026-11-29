import copy
from typing import List, Optional, Tuple
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from models.gnn_models import build_graphsage_model
from models.graph_utils import (
    StepCache,
    get_step_subgraph,
    predict_range_steps,
    predict_subgraph,
    set_seed,
    train_epochs,
)

class IncrementalGraphSAGE:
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
        """Zwraca niezależną kopię modelu i optymalizatora bez resetowania globalnego RNG."""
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
        set_seed(self.random_state * 1000 + step)
        train_epochs(self.model, self.optimizer, self.criterion, sub, n_epochs)

    def fit_predict_steps(
        self,
        data: Data,
        start_step: int,
        end_step: int,
        step_cache: Optional[StepCache] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Schemat test-then-train dla kroków [start_step, end_step]."""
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
        """Ewaluacja zamrożonego modelu (bez aktualizacji wag) na krokach [start_step, end_step]."""
        if not self.is_fitted_:
            raise RuntimeError("Model nie został jeszcze wytrenowany.")
        return predict_range_steps(
            self.model, data, start_step, end_step, self.device, step_cache=step_cache
        )