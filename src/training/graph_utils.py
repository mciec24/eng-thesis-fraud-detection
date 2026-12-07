"""
Operacje na grafie wspólne dla wszystkich wariantów GraphSAGE.

Moduł zawiera ustawianie ziarna losowości, wycinanie podgrafów obejmujących wybrane
kroki czasowe, pełnowsadową pętlę uczenia oraz wyznaczanie predykcji. Podgraf
reprezentowany jest jako krotka (x, edge_index, y, labeled_mask), gdzie labeled_mask
wskazuje wierzchołki o znanej etykiecie.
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
    """
    Ustawia ziarno losowości bibliotek random, NumPy i PyTorch.

    Przy dostępnej karcie graficznej ustawia również ziarno CUDA i wymusza
    deterministyczne algorytmy cuDNN. Nie gwarantuje to pełnej powtarzalności na karcie
    graficznej, ponieważ część operacji agregacji wykonywana jest tam niedeterministycznie.

    Args:
        seed: wartość ziarna.
    """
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
    Wycina podgraf obejmujący kroki czasowe od start_step do end_step włącznie.

    Zachowywane są wszystkie wierzchołki z tych kroków i krawędzie między nimi,
    a wierzchołki otrzymują nowe, kolejne indeksy. Wierzchołki o nieznanej etykiecie
    (y == 2) pozostają w podgrafie i przekazują informację sąsiadom, ale maska
    labeled_mask wyklucza je z funkcji straty i z oceny.

    Args:
        data: pełny graf zbioru Elliptic.
        start_step: pierwszy krok czasowy podgrafu.
        end_step: ostatni krok czasowy podgrafu.
        device: urządzenie, na które przenoszony jest podgraf; None pozostawia go
            na bieżącym urządzeniu.

    Returns:
        Krotka (x, edge_index, y, labeled_mask).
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
    """
    Wycina z góry podgrafy wszystkich kroków czasowych.

    Podgrafy pojedynczych kroków wykorzystywane są wielokrotnie - w uczeniu przyrostowym,
    przy predykcji oraz w kolejnych próbach strojenia - dlatego wycinane są jednorazowo
    i przechowywane w słowniku.

    Args:
        data: pełny graf zbioru Elliptic.
        device: urządzenie, na które przenoszone są podgrafy.

    Returns:
        Słownik przyporządkowujący numerowi kroku czasowego jego podgraf.
    """
    steps = sorted(int(s) for s in torch.unique(data.time_stamp).tolist())
    return {step: extract_subgraph(data, step, step, device) for step in steps}


def get_step_subgraph(
    data: Data,
    step: int,
    device: torch.device,
    step_cache: Optional[StepCache] = None,
) -> Subgraph:
    """
    Zwraca podgraf jednego kroku czasowego.

    Podgraf pobierany jest ze słownika step_cache, jeśli jest tam dostępny,
    a w przeciwnym razie wycinany z pełnego grafu.

    Args:
        data: pełny graf zbioru Elliptic.
        step: numer kroku czasowego.
        device: urządzenie, na które przenoszony jest podgraf.
        step_cache: słownik podgrafów utworzony przez build_step_subgraphs.

    Returns:
        Krotka (x, edge_index, y, labeled_mask).
    """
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
    """
    Uczy model przez zadaną liczbę epok na jednym podgrafie.

    W każdej epoce model przetwarza cały podgraf naraz (uczenie pełnowsadowe), a funkcja
    straty liczona jest wyłącznie dla wierzchołków o znanej etykiecie. Jeśli podgraf nie
    zawiera takich wierzchołków, model nie jest aktualizowany.

    Args:
        model: uczona sieć.
        optimizer: optymalizator parametrów modelu.
        criterion: funkcja straty.
        sub: podgraf w postaci krotki (x, edge_index, y, labeled_mask).
        n_epochs: liczba epok.
    """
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
    """
    Wyznacza prawdopodobieństwa klasy nielegalnej dla wierzchołków o znanej etykiecie.

    Model przełączany jest w tryb oceny (bez dropoutu, z zapamiętanymi statystykami
    normalizacji wsadowej), więc predykcja nie zmienia stanu modelu. Obliczenia
    wykonywane są bez wyznaczania gradientów.

    Args:
        model: wytrenowana sieć.
        sub: podgraf w postaci krotki (x, edge_index, y, labeled_mask).

    Returns:
        Krotka (etykiety, prawdopodobieństwa klasy nielegalnej).
    """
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
    """
    Wyznacza predykcje modelu krok po kroku, bez aktualizacji wag.

    Każdy krok czasowy przewidywany jest na podstawie jego własnego podgrafu. Kroki bez
    wierzchołków o znanej etykiecie są pomijane.

    Args:
        model: wytrenowana sieć.
        data: pełny graf zbioru Elliptic.
        start_step: pierwszy przewidywany krok czasowy.
        end_step: ostatni przewidywany krok czasowy.
        device: urządzenie, na którym wykonywane są obliczenia.
        step_cache: słownik podgrafów utworzony przez build_step_subgraphs.

    Returns:
        Krotka (etykiety, prawdopodobieństwa klasy nielegalnej, kroki czasowe predykcji).
    """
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