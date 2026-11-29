import copy
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import optuna
from optuna.samplers import TPESampler
import pandas as pd
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
from torch_geometric.data import Data

from models.base_models import get_temporal_cv_splits
from models.gnn_models import build_graphsage_model
from models.graph_utils import (
    StepCache,
    Subgraph,
    extract_subgraph,
    predict_range_steps,
    set_seed,
    train_epochs,
)

# Konfiguracja bazowa wsadowego GraphSAGE: model bazowy (Step 1) i pierwsza próba Optuny.
BASELINE_PARAMS: Dict[str, Any] = {
    "hidden_channels": 64,
    "dropout": 0.5,
    "aggr": "mean",
    "lr": 1e-3,
    "weight_decay": 5e-4,
    "epochs": 100,
}


def graph_cv_folds(data: Data, hp_end_step: int = 28) -> List[Tuple[int, int, int, int]]:
    """Te same podziały co w modelach tablicowych (get_temporal_cv_splits), zapisane jako zakresy kroków."""
    steps = data.time_stamp[data.time_stamp <= hp_end_step].cpu().numpy()
    steps_df = pd.DataFrame({"time_stamp": steps})
    folds = []
    for train_idx, val_idx in get_temporal_cv_splits(steps_df, n_splits=4, val_splits_steps=[3]):
        tr, va = steps[train_idx], steps[val_idx]
        folds.append((int(tr.min()), int(tr.max()), int(va.min()), int(va.max())))
    return folds


def train_full_batch_graphsage(
    model: nn.Module,
    train_subgraph: Subgraph,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
) -> nn.Module:
    """Trenuje model GraphSAGE wsadowo (full-batch) na podgrafie treningowym, od nowego optymalizatora."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_epochs(model, optimizer, nn.CrossEntropyLoss(), train_subgraph, epochs)
    return model


def fit_graphsage(
    train_subgraph: Subgraph,
    arch_name: str,
    in_channels: int,
    params: Dict[str, Any],
    seed: int,
    device: torch.device,
) -> nn.Module:
    """Ziarno -> nowy model -> trening od zera. Jedno miejsce dla wszystkich treningów wsadowych."""
    set_seed(seed)
    model = build_graphsage_model(
        arch_name=arch_name,
        in_channels=in_channels,
        hidden_channels=params["hidden_channels"],
        dropout=params["dropout"],
        aggr=params["aggr"],
    ).to(device)
    return train_full_batch_graphsage(
        model=model,
        train_subgraph=train_subgraph,
        epochs=params["epochs"],
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )


def retrain_predict_graph_steps(
    data: Data,
    arch_name: str,
    in_channels: int,
    params: Dict[str, Any],
    stream_start: int,
    stream_end: int,
    device: torch.device,
    step_cache: Optional[StepCache] = None,
    window_size: Optional[int] = None,
    random_state: int = 1,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Wsadowy GraphSAGE z ponownym trenowaniem po każdym kroku (batch retraining).
    Dla każdego kroku t z [stream_start, stream_end]:
      1. nowy model (ten sam seed i hiperparametry co model wsadowy) trenowany OD ZERA
         na podgrafie kroków 1..t-1 (albo t-window_size..t-1 przy oknie przesuwnym),
      2. predykcja dla kroku t (bez aktualizacji wag).
    Etykiety kroku t trafiają do danych uczących dopiero przy kroku t+1.
    """
    y_true: List[int] = []
    y_proba: List[float] = []
    eval_steps: List[int] = []

    for current_step in range(stream_start, stream_end + 1):
        fit_start = 1 if window_size is None else max(1, current_step - window_size)
        fit_end = current_step - 1
        train_sub = extract_subgraph(data, fit_start, fit_end, device)

        model = fit_graphsage(train_sub, arch_name, in_channels, params, random_state, device)
        step_y, step_proba, step_ids = predict_range_steps(
            model, data, current_step, current_step, device, step_cache=step_cache
        )
        y_true.extend(step_y.tolist())
        y_proba.extend(step_proba.tolist())
        eval_steps.extend(step_ids.tolist())

        if verbose:
            print(
                f"[Retrain] krok {current_step}: fit na krokach {fit_start}-{fit_end} "
                f"(etykietowane n={int(train_sub[3].sum().item())}), predykcja n={len(step_y)}"
            )

        del model, train_sub
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return np.array(y_true), np.array(y_proba), np.array(eval_steps)


def tune_batch_graphsage(
    data: Data,
    in_channels: int,
    arch_name: str,
    device: torch.device,
    step_cache: Optional[StepCache] = None,
    cv_folds: Optional[List[Tuple[int, int, int, int]]] = None,
    n_trials: int = 30,
    random_state: int = 1,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Optymalizuje hiperparametry wsadowego GraphSAGE za pomocą Optuny (TPE)
    w 4-foldowym Temporal CV na krokach 1-28 (średnia makro PR-AUC po blokach
    17-19, 20-22, 23-25, 26-28).
    Kroki 29-34 pozostają nietknięte pod dobór progu decyzyjnego w Step 3.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    folds = cv_folds if cv_folds is not None else graph_cv_folds(data)

    fold_train_subgraphs: List[Tuple[Subgraph, int, int]] = [
        (extract_subgraph(data, tr_start, tr_end, device), val_start, val_end)
        for tr_start, tr_end, val_start, val_end in folds
    ]

    best_pr_auc = -1.0
    best_params: Optional[Dict[str, Any]] = None
    trial_rows: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_pr_auc, best_params

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        params: Dict[str, Any] = {
            "hidden_channels": trial.suggest_categorical("hidden_channels", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.6),
            "aggr": trial.suggest_categorical("aggr", ["mean", "max"]),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "epochs": trial.suggest_int("epochs", 30, 200, step=10),
        }

        fold_scores: List[float] = []
        for fold_idx, (train_sub, val_start, val_end) in enumerate(fold_train_subgraphs):
            trained_model = fit_graphsage(
                train_sub, arch_name, in_channels, params,
                seed=random_state * 100 + fold_idx, device=device,
            )
            val_y, val_proba, _ = predict_range_steps(
                trained_model, data, val_start, val_end, device, step_cache=step_cache
            )

            if not np.isfinite(val_proba).all():
                trial_rows.append(
                    {"trial_number": trial.number, "val_pr_auc": np.nan,
                     "status": "DIVERGED", **params}
                )
                raise optuna.TrialPruned("Non-finite probabilities")

            if (val_y == 1).sum() == 0:
                warnings.warn(
                    f"Pominięto fold {fold_idx} ({val_start}-{val_end}) w trialu {trial.number}: "
                    "brak klasy pozytywnej.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            fold_scores.append(float(average_precision_score(val_y, val_proba)))

        mean_pr_auc = float(np.mean(fold_scores)) if fold_scores else 0.0
        is_new_best = mean_pr_auc > best_pr_auc
        if is_new_best:
            best_pr_auc = mean_pr_auc
            best_params = copy.deepcopy(params)

        trial_rows.append(
            {"trial_number": trial.number, "val_pr_auc": mean_pr_auc,
             "status": "COMPLETE", **params}
        )

        marker = " *BEST*" if is_new_best else ""
        print(
            f"[{trial.number + 1:02d}/{n_trials}] Val (17-28, {len(folds)} folds) "
            f"Mean PR-AUC: {mean_pr_auc:.4f} (best: {best_pr_auc:.4f}) | "
            f"h={params['hidden_channels']:3d}, aggr={params['aggr']:4s}, "
            f"drop={params['dropout']:.2f}, ep={params['epochs']:3d}, "
            f"lr={params['lr']:.5f}, wd={params['weight_decay']:.5f}{marker}"
        )
        return mean_pr_auc

    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(dict(BASELINE_PARAMS))
    study.optimize(objective, n_trials=n_trials)

    if best_params is None:
        raise RuntimeError("Żadna próba w Optunie nie zakończyła się poprawnie.")

    trials_df = (
        pd.DataFrame(trial_rows)
        .sort_values(by="val_pr_auc", ascending=False, na_position="last", kind="mergesort")
        .reset_index(drop=True)
    )

    print(
        f"\n>>> Najlepsze parametry ({arch_name}, Temporal CV 17-28 Mean PR-AUC = "
        f"{best_pr_auc:.4f}): {best_params}"
    )
    return best_params, trials_df