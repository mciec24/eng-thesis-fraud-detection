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
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import subgraph

from models.gnn_models import DeepGraphSAGEModel, GraphSAGEModel
from models.incremental_graphsage import StepCache, set_seed

RangeSubgraph = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

# 4 foldy Temporal CV na krokach 1-28 — w 100% symetryczne z Batch LogReg i Batch XGBoost
DEFAULT_CV_FOLDS: List[Tuple[int, int, int, int]] = [
    (1, 16, 17, 19),
    (1, 19, 20, 22),
    (1, 22, 23, 25),
    (1, 25, 26, 28),
]


def build_graphsage_model(
    arch_name: str,
    in_channels: int,
    hidden_channels: int = 64,
    out_channels: int = 2,
    dropout: float = 0.5,
    aggr: str = "mean",
) -> nn.Module:
    if arch_name == "2-Layer-Base":
        return GraphSAGEModel(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            dropout=dropout,
            aggr=aggr,
        )
    if arch_name == "3-Layer-Residual":
        return DeepGraphSAGEModel(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=3,
            dropout=dropout,
            aggr=aggr,
        )
    raise ValueError(f"Nieznana architektura: {arch_name}")


def extract_range_subgraph(
    data: Data,
    start_step: int,
    end_step: int,
    device: torch.device,
) -> RangeSubgraph:
    """
    Wyodrębnia podgraf z przedziału [start_step, end_step].
    Węzły nieetykietowane (y == 2) pozostają w grafie do propagacji wiadomości,
    natomiast labeled_mask wyklucza je z funkcji straty i ewaluacji.
    """
    range_mask = (data.time_stamp >= start_step) & (data.time_stamp <= end_step)
    edge_index_sub, _ = subgraph(
        range_mask,
        data.edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes,
    )
    x_sub = data.x[range_mask].to(device)
    y_sub = data.y[range_mask].to(device)
    time_sub = data.time_stamp[range_mask].to(device)
    labeled_mask = y_sub != 2
    edge_index_sub = edge_index_sub.to(device)
    return x_sub, edge_index_sub, y_sub, time_sub, labeled_mask


def train_full_batch_graphsage(
    model: nn.Module,
    train_subgraph: RangeSubgraph,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
) -> nn.Module:
    """Trenuje model GraphSAGE wsadowo (full-batch) na podgrafie treningowym."""
    x_train, edge_index_train, y_train, _, labeled_mask = train_subgraph
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(x_train, edge_index_train)
        loss = criterion(out[labeled_mask], y_train[labeled_mask])
        loss.backward()
        optimizer.step()

    return model


def predict_range_steps(
    model: nn.Module,
    data: Data,
    start_step: int,
    end_step: int,
    device: torch.device,
    step_cache: Optional[StepCache] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generuje predykcje krok po kroku w przedziale [start_step, end_step] bez aktualizacji wag."""
    model.eval()
    y_true: List[int] = []
    y_proba: List[float] = []
    eval_steps: List[int] = []

    with torch.no_grad():
        for step in range(start_step, end_step + 1):
            if step_cache is not None and step in step_cache:
                x_step, edge_index_step, y_step, labeled_mask = step_cache[step]
                x_step = x_step.to(device)
                edge_index_step = edge_index_step.to(device)
                y_step = y_step.to(device)
                labeled_mask = labeled_mask.to(device)
            else:
                x_step, edge_index_step, y_step, _, labeled_mask = extract_range_subgraph(
                    data, step, step, device
                )

            if not labeled_mask.any():
                continue

            out = model(x_step, edge_index_step)
            probs = F.softmax(out[labeled_mask], dim=1)[:, 1].cpu().numpy()
            trues = y_step[labeled_mask].cpu().numpy()

            y_true.extend(trues.tolist())
            y_proba.extend(probs.tolist())
            eval_steps.extend([step] * len(trues))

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
    folds = cv_folds if cv_folds is not None else DEFAULT_CV_FOLDS

    # Jednorazowa ekstrakcja podgrafów treningowych dla wszystkich foldów CV
    fold_train_subgraphs: List[Tuple[RangeSubgraph, int, int]] = [
        (extract_range_subgraph(data, tr_start, tr_end, device), val_start, val_end)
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
            set_seed(random_state * 100 + fold_idx)

            model = build_graphsage_model(
                arch_name=arch_name,
                in_channels=in_channels,
                hidden_channels=params["hidden_channels"],
                dropout=params["dropout"],
                aggr=params["aggr"],
            ).to(device)

            trained_model = train_full_batch_graphsage(
                model=model,
                train_subgraph=train_sub,
                epochs=params["epochs"],
                lr=params["lr"],
                weight_decay=params["weight_decay"],
            )

            val_y, val_proba, _ = predict_range_steps(
                trained_model, data, val_start, val_end, device, step_cache=step_cache
            )

            if not np.isfinite(val_proba).all():
                trial_rows.append(
                    {
                        "trial_number": trial.number,
                        "val_pr_auc": np.nan,
                        "status": "DIVERGED",
                        **params,
                    }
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
            {
                "trial_number": trial.number,
                "val_pr_auc": mean_pr_auc,
                "status": "COMPLETE",
                **params,
            }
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

    # Próba nr 0 = punkt bazowy (gwarantuje wynik nie gorszy niż Baseline)
    study.enqueue_trial(
        {
            "hidden_channels": 64,
            "dropout": 0.5,
            "aggr": "mean",
            "lr": 1e-3,
            "weight_decay": 5e-4,
            "epochs": 100,
        }
    )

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