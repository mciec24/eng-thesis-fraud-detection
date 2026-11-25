import copy
import random
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

from models.gnn_models import DeepGraphSAGEModel, GraphSAGEModel

StepSubgraph = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
StepCache = Dict[int, StepSubgraph]


def set_seed(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_step_subgraphs(
    data: Data,
    device: Optional[torch.device] = None,
) -> StepCache:
    """Jednorazowo ekstrahuje podgrafy dla każdego kroku czasowego (cache pod szybki trening i Optunę)."""
    cache: StepCache = {}
    steps = sorted(int(s) for s in torch.unique(data.time_stamp).tolist())
    for step in steps:
        step_mask = data.time_stamp == step
        edge_index_step, _ = subgraph(
            step_mask,
            data.edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes,
        )
        x_step = data.x[step_mask]
        y_step = data.y[step_mask]
        labeled_mask = y_step != 2
        if device is not None:
            x_step = x_step.to(device)
            edge_index_step = edge_index_step.to(device)
            y_step = y_step.to(device)
            labeled_mask = labeled_mask.to(device)
        cache[step] = (x_step, edge_index_step, y_step, labeled_mask)
    return cache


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

        self.model = self._build_model().to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.criterion = nn.CrossEntropyLoss()

        self.is_fitted_: bool = False
        self.last_step_: Optional[int] = None

    def _build_model(self) -> nn.Module:
        if self.arch_name == "2-Layer-Base":
            return GraphSAGEModel(
                in_channels=self.in_channels,
                hidden_channels=self.hidden_channels,
                out_channels=self.out_channels,
                dropout=self.dropout,
                aggr=self.aggr,
            )
        if self.arch_name == "3-Layer-Residual":
            return DeepGraphSAGEModel(
                in_channels=self.in_channels,
                hidden_channels=self.hidden_channels,
                out_channels=self.out_channels,
                num_layers=3,
                dropout=self.dropout,
                aggr=self.aggr,
            )
        raise ValueError(f"Nieznana architektura: {self.arch_name}")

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

    @staticmethod
    def _get_step_subgraph(
        data: Data,
        step: int,
        step_cache: Optional[StepCache] = None,
    ) -> StepSubgraph:
        if step_cache is not None and step in step_cache:
            return step_cache[step]
        step_mask = data.time_stamp == step
        edge_index_step, _ = subgraph(
            step_mask,
            data.edge_index,
            relabel_nodes=True,
            num_nodes=data.num_nodes,
        )
        x_step = data.x[step_mask]
        y_step = data.y[step_mask]
        labeled_mask = y_step != 2
        return x_step, edge_index_step, y_step, labeled_mask

    def _train_on_step(
        self,
        x_step: torch.Tensor,
        edge_index_step: torch.Tensor,
        y_step: torch.Tensor,
        labeled_mask: torch.Tensor,
        n_epochs: int,
    ) -> None:
        if not labeled_mask.any():
            return
        self.model.train()
        for _ in range(n_epochs):
            self.optimizer.zero_grad()
            out = self.model(x_step, edge_index_step)
            loss = self.criterion(out[labeled_mask], y_step[labeled_mask])
            loss.backward()
            self.optimizer.step()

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
            torch.manual_seed(self.random_state * 1000 + current_step)
            x_step, edge_index_step, y_step, labeled_mask = self._get_step_subgraph(
                data, current_step, step_cache
            )
            x_step = x_step.to(self.device)
            edge_index_step = edge_index_step.to(self.device)
            y_step = y_step.to(self.device)
            labeled_mask = labeled_mask.to(self.device)

            if labeled_mask.any() and torch.unique(y_step[labeled_mask]).numel() < 2:
                warnings.warn(
                    f"Krok {current_step} zawiera tylko jedną klasę etykiet. "
                    "Aktualizacja może przesunąć bias modelu.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            if not self.is_fitted_:
                set_seed(self.random_state * 1000 + current_step)
                self._train_on_step(
                    x_step, edge_index_step, y_step, labeled_mask, self.init_epochs
                )
                self.is_fitted_ = True
            else:
                if labeled_mask.any():
                    self.model.eval()
                    with torch.no_grad():
                        out = self.model(x_step, edge_index_step)
                        probs = F.softmax(out[labeled_mask], dim=1)[:, 1].cpu().numpy()
                        trues = y_step[labeled_mask].cpu().numpy()

                    y_true.extend(trues.tolist())
                    y_proba.extend(probs.tolist())
                    eval_steps.extend([current_step] * len(trues))

                set_seed(self.random_state * 1000 + current_step)
                self._train_on_step(
                    x_step, edge_index_step, y_step, labeled_mask, self.epochs_per_step
                )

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

        self.model.eval()
        y_true: List[int] = []
        y_proba: List[float] = []
        eval_steps: List[int] = []

        with torch.no_grad():
            for current_step in range(start_step, end_step + 1):
                x_step, edge_index_step, y_step, labeled_mask = self._get_step_subgraph(
                    data, current_step, step_cache
                )
                if not labeled_mask.any():
                    continue

                x_step = x_step.to(self.device)
                edge_index_step = edge_index_step.to(self.device)
                y_step = y_step.to(self.device)
                labeled_mask = labeled_mask.to(self.device)

                out = self.model(x_step, edge_index_step)
                probs = F.softmax(out[labeled_mask], dim=1)[:, 1].cpu().numpy()
                trues = y_step[labeled_mask].cpu().numpy()

                y_true.extend(trues.tolist())
                y_proba.extend(probs.tolist())
                eval_steps.extend([current_step] * len(trues))

        return np.array(y_true), np.array(y_proba), np.array(eval_steps)