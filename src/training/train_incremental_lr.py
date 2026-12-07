"""
Strojenie hiperparametrów przyrostowej regresji logistycznej w ocenie sekwencyjnej.
"""

from typing import Any, Dict, List, Optional, Tuple
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from models.incremental_logreg import IncrementalLogReg


def run_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 1,
    hp_start_step: int = 17,
    hp_end_step: int = 28,
    block_size: int = 3,
) -> Tuple[IncrementalLogReg, Dict[str, Any], np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Dobiera hiperparametry przyrostowej regresji logistycznej przeszukiwaniem siatki.

    Siatka obejmuje 126 konfiguracji: dla każdej liczby epok na krok (1, 3 lub 5)
    36 kombinacji alpha i eta0 ze stałym krokiem uczenia oraz 6 wartości alpha
    z harmonogramem "optimal". Każda konfiguracja przechodzi kroki od 1 do hp_end_step
    w schemacie test-then-train. Pierwszy krok służy do inicjalizacji, predykcje
    z kroków od 2 do hp_start_step - 1 stanowią okres rozgrzewki i są pomijane, a
    predykcje z kroków od hp_start_step do hp_end_step oceniane są w blokach długości
    block_size. Kryterium jest średnie PR-AUC z bloków (domyślnie 17-19, 20-22, 23-25
    i 26-28), czyli te same bloki co w czasowej walidacji krzyżowej modeli wsadowych.
    Konfiguracje, dla których wystąpiła rozbieżność numeryczna (przepełnienie, wartości
    NaN lub nieskończone), oznaczane są jako DIVERGED i pomijane. Kroki po hp_end_step
    nie są wykorzystywane i pozostają do doboru progu.

    Args:
        X_train: cechy kroków uczących wraz z kolumną time_stamp.
        y_train: etykiety o tym samym indeksie co X_train.
        random_state: ziarno generatora liczb losowych modeli.
        hp_start_step: pierwszy krok oceniany przy strojeniu.
        hp_end_step: ostatni krok oceniany przy strojeniu.
        block_size: długość bloku walidacyjnego w krokach.

    Returns:
        Krotka (najlepszy model w stanie po kroku hp_end_step, jego hiperparametry,
        etykiety i prawdopodobieństwa z kroków od hp_start_step do hp_end_step,
        ramka danych z wynikami wszystkich konfiguracji posortowana malejąco według
        walidacyjnego PR-AUC).

    Raises:
        ValueError: gdy indeksy X_train i y_train się różnią, block_size nie jest
            dodatnie, liczba ocenianych kroków nie jest jego wielokrotnością albo
            uczenie zgłosiło błąd niezwiązany z rozbieżnością numeryczną.
        RuntimeError: gdy żadna konfiguracja nie zakończyła się poprawnie.
    """
    if not X_train.index.equals(y_train.index):
        raise ValueError("X_train i y_train muszą mieć identyczne indeksy.")
    if block_size <= 0:
        raise ValueError("Parametr block_size musi być większy od 0.")

    mask_hp_data = X_train["time_stamp"] <= hp_end_step
    X_train_hp = X_train.loc[mask_hp_data]
    y_train_hp = y_train.loc[mask_hp_data]

    eval_steps_unique = [
        int(s)
        for s in sorted(X_train_hp["time_stamp"].unique())
        if hp_start_step <= int(s) <= hp_end_step
    ]
    if not eval_steps_unique or len(eval_steps_unique) % block_size != 0:
        raise ValueError(
            f"Liczba kroków w oknie [{hp_start_step}, {hp_end_step}] "
            f"({len(eval_steps_unique)}) musi być dodatnią wielokrotnością block_size={block_size}."
        )

    eval_blocks: List[List[int]] = [
        eval_steps_unique[i : i + block_size]
        for i in range(0, len(eval_steps_unique), block_size)
    ]

    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    eta0s = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2]
    epochs_per_step_values = [1, 3, 5]

    param_grid: List[Dict[str, Any]] = []
    for eps in epochs_per_step_values:
        for alpha in alphas:
            for eta0 in eta0s:
                param_grid.append(
                    {"alpha": alpha, "learning_rate": "constant", "eta0": eta0,
                     "epochs_per_step": eps}
                )
        for alpha in alphas:
            param_grid.append(
                {"alpha": alpha, "learning_rate": "optimal", "epochs_per_step": eps}
            )

    total = len(param_grid)
    best_pr_auc = -1.0
    best_bundle: Optional[
        Tuple[IncrementalLogReg, Dict[str, Any], np.ndarray, np.ndarray]
    ] = None
    grid_rows: List[Dict[str, Any]] = []

    for idx, params in enumerate(param_grid, start=1):
        candidate = IncrementalLogReg(random_state=random_state, **params)
        try:
            val_y, val_proba, val_steps = candidate.fit_predict_steps(
                X_train_hp, y_train_hp
            )
            if not np.isfinite(val_proba).all():
                raise FloatingPointError("Non-finite probabilities")
        except (ValueError, FloatingPointError) as exc:
            msg = str(exc).lower()
            if (
                isinstance(exc, ValueError)
                and "overflow" not in msg
                and "nan" not in msg
                and "infinity" not in msg
            ):
                raise
            mean_pr_auc = np.nan
            status = "DIVERGED"
            status_display = "DIVERGED (Overflow/NaN)"
        else:
            block_scores: List[float] = []
            for block_steps in eval_blocks:
                block_mask = np.isin(val_steps, block_steps)
                y_block = val_y[block_mask]
                proba_block = val_proba[block_mask]

                if (y_block == 1).sum() == 0:
                    warnings.warn(
                        f"Pominięto blok {block_steps} dla konfiguracji #{idx}: brak klasy pozytywnej.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue

                block_scores.append(float(average_precision_score(y_block, proba_block)))

            mean_pr_auc = float(np.mean(block_scores)) if block_scores else 0.0
            status = "COMPLETE"
            status_display = f"{mean_pr_auc:.4f}"

            hp_eval_mask = (val_steps >= hp_start_step) & (val_steps <= hp_end_step)
            val_y_hp = val_y[hp_eval_mask]
            val_proba_hp = val_proba[hp_eval_mask]

            if mean_pr_auc > best_pr_auc:
                best_pr_auc = mean_pr_auc
                best_bundle = (candidate, params, val_y_hp, val_proba_hp)

        eta_display = f"{params['eta0']}" if "eta0" in params else "-"
        print(
            f"[{idx:02d}/{total}] lr={params['learning_rate']:<8} | "
            f"alpha={params['alpha']:<6} | eta0={eta_display:<6} | "
            f"ep={params['epochs_per_step']} -> "
            f"Val ({hp_start_step}-{hp_end_step}, {len(eval_blocks)}x{block_size} blk) "
            f"Mean PR-AUC: {status_display}"
        )

        grid_rows.append(
            {
                "learning_rate": params["learning_rate"],
                "alpha": params["alpha"],
                "eta0": params.get("eta0", np.nan),
                "epochs_per_step": params["epochs_per_step"],
                "val_pr_auc": mean_pr_auc,
                "status": status,
            }
        )

    if best_bundle is None:
        raise RuntimeError("Żadna kombinacja w Grid Search nie zakończyła się poprawnie.")

    grid_df = (
        pd.DataFrame(grid_rows)
        .sort_values(by="val_pr_auc", ascending=False, na_position="last", kind="mergesort")
        .reset_index(drop=True)
    )

    best_model, best_params, best_val_y, best_val_proba = best_bundle
    print(
        f"\n>>> Najlepsze parametry (Val {hp_start_step}-{hp_end_step} Mean Block PR-AUC = "
        f"{best_pr_auc:.4f}): {best_params}"
    )
    return best_model, best_params, best_val_y, best_val_proba, grid_df