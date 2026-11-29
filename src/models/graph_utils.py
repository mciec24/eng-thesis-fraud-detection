"""
Wspólne operacje na grafie dla GraphSAGE wsadowego i przyrostowego:
ziarno losowości, wycinanie podgrafów, pętla treningowa i predykcja.
Plik: src/models/graph_utils.py
"""
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

Subgraph = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
StepCache = Dict[int, Subgraph]

UNKNOWN_LABEL = 2


def set_seed(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def extract_subgraph(
    data: Data,
    start_step: int,
    end_step: int,
    device: Optional[torch.device] = None,
) -> Subgraph:
    """
    Wyodrębnia podgraf z kroków [start_step, end_step].
    Węzły nieetykietowane (y == 2) pozostają w grafie do propagacji wiadomości,
    a labeled_mask wyklucza je z funkcji straty i ewaluacji.
    """
    mask = (data.time_stamp >= start_step) & (data.time_stamp <= end_step)
    edge_index, _ = subgraph(
        mask, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes
    )
    x = data.x[mask]
    y = data.y[mask]
    labeled_mask = y != UNKNOWN_LABEL
    if device is not None:
        x, edge_index, y, labeled_mask = (
            t.to(device) for t in (x, edge_index, y, labeled_mask)
        )
    return x, edge_index, y, labeled_mask


def build_step_subgraphs(data: Data, device: Optional[torch.device] = None) -> StepCache:
    """Jednorazowo ekstrahuje podgrafy dla każdego kroku czasowego (cache pod trening i Optunę)."""
    steps = sorted(int(s) for s in torch.unique(data.time_stamp).tolist())
    return {step: extract_subgraph(data, step, step, device) for step in steps}


def get_step_subgraph(
    data: Data,
    step: int,
    device: torch.device,
    step_cache: Optional[StepCache] = None,
) -> Subgraph:
    """Podgraf jednego kroku: z cache, jeśli jest, w przeciwnym razie wycinany na bieżąco."""
    if step_cache is not None and step in step_cache:
        sub = step_cache[step]
    else:
        sub = extract_subgraph(data, step, step)
    x, edge_index, y, labeled_mask = (t.to(device) for t in sub)
    return x, edge_index, y, labeled_mask


def train_epochs(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    sub: Subgraph,
    n_epochs: int,
) -> None:
    """Pełnowsadowy trening na podgrafie; strata liczona tylko na węzłach z etykietą."""
    x, edge_index, y, labeled_mask = sub
    if not labeled_mask.any():
        return
    model.train()
    for _ in range(n_epochs):
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = criterion(out[labeled_mask], y[labeled_mask])
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict_subgraph(model: nn.Module, sub: Subgraph) -> Tuple[np.ndarray, np.ndarray]:
    """Zwraca (etykiety, P(klasa nielegalna)) dla węzłów z etykietą; bez aktualizacji wag."""
    x, edge_index, y, labeled_mask = sub
    model.eval()
    out = model(x, edge_index)
    probs = F.softmax(out[labeled_mask], dim=1)[:, 1].cpu().numpy()
    trues = y[labeled_mask].cpu().numpy()
    return trues, probs


def predict_range_steps(
    model: nn.Module,
    data: Data,
    start_step: int,
    end_step: int,
    device: torch.device,
    step_cache: Optional[StepCache] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predykcje krok po kroku w [start_step, end_step] bez aktualizacji wag."""
    y_true: List[int] = []
    y_proba: List[float] = []
    eval_steps: List[int] = []

    for step in range(start_step, end_step + 1):
        sub = get_step_subgraph(data, step, device, step_cache)
        if not sub[3].any():
            continue
        trues, probs = predict_subgraph(model, sub)
        y_true.extend(trues.tolist())
        y_proba.extend(probs.tolist())
        eval_steps.extend([step] * len(trues))

    return np.array(y_true), np.array(y_proba), np.array(eval_steps)