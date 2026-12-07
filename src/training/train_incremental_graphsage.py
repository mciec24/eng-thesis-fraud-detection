"""
Strojenie hiperparametrów przyrostowego GraphSAGE w ocenie sekwencyjnej.
"""

from typing import Any, Dict, List, Optional, Tuple
import warnings
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score
import torch
from torch_geometric.data import Data

from training.graph_utils import StepCache
from models.incremental_graphsage import IncrementalGraphSAGE

def tune_incremental_graphsage(
    data: Data,
    in_channels: int,
    arch_name: str,
    step_cache: StepCache,
    n_trials: int = 30,
    random_state: int = 1,
    device: Optional[str] = None,
    hp_start_step: int = 17,
    hp_end_step: int = 28,
    block_size: int = 3,
) -> Tuple[IncrementalGraphSAGE, Dict[str, Any], np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Dobiera hiperparametry przyrostowego GraphSAGE za pomocą biblioteki Optuna.

    Każda konfiguracja przechodzi kroki od 1 do hp_end_step w schemacie test-then-train.
    Pierwszy krok służy do inicjalizacji, predykcje z kroków od 2 do hp_start_step - 1
    stanowią okres rozgrzewki i są pomijane, a predykcje z kroków od hp_start_step do
    hp_end_step oceniane są w blokach długości block_size. Kryterium jest średnie PR-AUC
    z bloków (domyślnie 17-19, 20-22, 23-25 i 26-28), czyli te same bloki co w czasowej
    walidacji krzyżowej modeli wsadowych. Pierwszą próbą jest konfiguracja bazowa,
    a próby generujące wartości nieskończone lub nieokreślone są odrzucane. Kroki
    po hp_end_step nie są wykorzystywane i pozostają do doboru progu.

    Args:
        data: pełny graf zbioru Elliptic.
        in_channels: liczba cech wejściowych wierzchołka.
        arch_name: nazwa architektury ("2-Layer-Base" lub "3-Layer-Residual").
        step_cache: słownik podgrafów utworzony przez build_step_subgraphs.
        n_trials: liczba prób.
        random_state: ziarno algorytmu TPE i modeli.
        device: urządzenie obliczeń; None oznacza wybór automatyczny.
        hp_start_step: pierwszy krok oceniany przy strojeniu.
        hp_end_step: ostatni krok oceniany przy strojeniu.
        block_size: długość bloku walidacyjnego w krokach.

    Returns:
        Krotka (najlepszy model w stanie po kroku hp_end_step, jego hiperparametry,
        etykiety i prawdopodobieństwa z kroków od hp_start_step do hp_end_step,
        ramka danych z wynikami wszystkich prób posortowana malejąco według
        walidacyjnego PR-AUC).

    Raises:
        ValueError: gdy block_size nie jest dodatnie lub liczba ocenianych kroków nie
            jest jego wielokrotnością.
        RuntimeError: gdy żadna próba nie zakończyła się poprawnie.
    """
    if block_size <= 0:
        raise ValueError("Parametr block_size musi być większy od 0.")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    eval_steps_unique = list(range(hp_start_step, hp_end_step + 1))
    if not eval_steps_unique or len(eval_steps_unique) % block_size != 0:
        raise ValueError(
            f"Liczba kroków w oknie [{hp_start_step}, {hp_end_step}] "
            f"({len(eval_steps_unique)}) musi być dodatnią wielokrotnością block_size={block_size}."
        )

    eval_blocks: List[List[int]] = [
        eval_steps_unique[i : i + block_size]
        for i in range(0, len(eval_steps_unique), block_size)
    ]

    best_pr_auc = -1.0
    best_bundle: Optional[
        Tuple[IncrementalGraphSAGE, Dict[str, Any], np.ndarray, np.ndarray]
    ] = None
    trial_rows: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        """
        Ocenia jedną konfigurację hiperparametrów zaproponowaną przez Optunę.

        Bloki, w których nie ma transakcji nielegalnych, są pomijane z ostrzeżeniem.
        Najlepszy dotąd model zapamiętywany jest wraz z predykcjami, aby nie trzeba było
        uczyć go ponownie po zakończeniu strojenia.

        Args:
            trial: bieżąca próba Optuny.

        Returns:
            Średnie walidacyjne PR-AUC z bloków.

        Raises:
            optuna.TrialPruned: gdy predykcje zawierają wartości nieskończone lub
                nieokreślone.
        """
        nonlocal best_pr_auc, best_bundle

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        params: Dict[str, Any] = {
            "hidden_channels": trial.suggest_categorical("hidden_channels", [32, 64, 128]),
            "dropout": trial.suggest_float("dropout", 0.1, 0.6),
            "aggr": trial.suggest_categorical("aggr", ["mean", "max"]),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
            "epochs_per_step": trial.suggest_int("epochs_per_step", 1, 15),
            "init_epochs": trial.suggest_int("init_epochs", 5, 50),
        }

        candidate = IncrementalGraphSAGE(
            in_channels=in_channels,
            arch_name=arch_name,
            random_state=random_state,
            device=device,
            **params,
        )
        val_y, val_proba, val_steps = candidate.fit_predict_steps(
            data, 1, hp_end_step, step_cache=step_cache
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
            print(
                f"[{trial.number + 1:02d}/{n_trials}] DIVERGED (NaN/Inf) | "
                f"h={params['hidden_channels']:3d}, ep={params['epochs_per_step']:2d}, "
                f"init={params['init_epochs']:2d}, lr={params['lr']:.5f}"
            )
            raise optuna.TrialPruned("Non-finite probabilities")

        block_scores: List[float] = []
        for block_steps in eval_blocks:
            block_mask = np.isin(val_steps, block_steps)
            y_block = val_y[block_mask]
            proba_block = val_proba[block_mask]

            if (y_block == 1).sum() == 0:
                warnings.warn(
                    f"Pominięto blok {block_steps} w trialu {trial.number}: brak klasy pozytywnej.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            block_scores.append(float(average_precision_score(y_block, proba_block)))

        mean_pr_auc = float(np.mean(block_scores)) if block_scores else 0.0

        hp_eval_mask = (val_steps >= hp_start_step) & (val_steps <= hp_end_step)
        val_y_hp = val_y[hp_eval_mask]
        val_proba_hp = val_proba[hp_eval_mask]

        is_new_best = mean_pr_auc > best_pr_auc
        if is_new_best:
            best_pr_auc = mean_pr_auc
            best_bundle = (candidate, params, val_y_hp, val_proba_hp)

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
            f"[{trial.number + 1:02d}/{n_trials}] Val ({hp_start_step}-{hp_end_step}, "
            f"{len(eval_blocks)}x{block_size} blk) Mean PR-AUC: "
            f"{mean_pr_auc:.4f} (best: {best_pr_auc:.4f}) | "
            f"h={params['hidden_channels']:3d}, aggr={params['aggr']:4s}, "
            f"drop={params['dropout']:.2f}, ep={params['epochs_per_step']:2d}, "
            f"init={params['init_epochs']:2d}, lr={params['lr']:.5f}, "
            f"wd={params['weight_decay']:.5f}{marker}"
        )
        return mean_pr_auc

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    study.enqueue_trial(
        {
            "hidden_channels": 64,
            "dropout": 0.5,
            "aggr": "mean",
            "lr": 1e-3,
            "weight_decay": 5e-4,
            "epochs_per_step": 5,
            "init_epochs": 5,
        }
    )

    study.optimize(objective, n_trials=n_trials)

    if best_bundle is None:
        raise RuntimeError("Żadna próba w Optunie nie zakończyła się poprawnie.")

    trials_df = (
        pd.DataFrame(trial_rows)
        .sort_values(by="val_pr_auc", ascending=False, na_position="last", kind="mergesort")
        .reset_index(drop=True)
    )

    best_model, best_params, best_val_y, best_val_proba = best_bundle
    print(
        f"\n>>> Najlepsze parametry ({arch_name}, Val {hp_start_step}-{hp_end_step} "
        f"Mean Block PR-AUC = {best_pr_auc:.4f}): {best_params}"
    )
    return best_model, best_params, best_val_y, best_val_proba, trials_df