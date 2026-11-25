from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from models.incremental_xgboost import IncrementalXGBoost


def tune_incremental_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 50,
    random_state: int = 1,
    hp_start_step: int = 17,
    hp_end_step: int = 28,
    block_size: int = 3,
) -> Tuple[IncrementalXGBoost, Dict[str, Any], np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Optymalizuje hiperparametry IncrementalXGBoost za pomocą Optuny (TPE)
    w schemacie prequential z funkcją celu w 100% symetryczną z Batch Temporal CV:
    - krok 1: init,
    - kroki 2..(hp_start_step - 1): burn-in (pomijane w metryce),
    - kroki hp_start_step..hp_end_step: średnia makro PR-AUC po blokach długości block_size
      (domyślnie 4 bloki: 17-19, 20-22, 23-25, 26-28).
    Kroki > hp_end_step (29-34) pozostają nietknięte pod dobór progu decyzyjnego.
    """
    if not X_train.index.equals(y_train.index):
        raise ValueError("X_train i y_train muszą mieć identyczne indeksy.")
    if block_size <= 0:
        raise ValueError("Parametr block_size musi być większy od 0.")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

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

    best_pr_auc = -1.0
    best_bundle: Optional[
        Tuple[IncrementalXGBoost, Dict[str, Any], np.ndarray, np.ndarray]
    ] = None
    trial_rows: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_pr_auc, best_bundle

        params: Dict[str, Any] = {
            "trees_per_step": trial.suggest_int("trees_per_step", 1, 15),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        }

        candidate = IncrementalXGBoost(random_state=random_state, **params)
        val_y, val_proba, val_steps = candidate.fit_predict_steps(X_train_hp, y_train_hp)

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
                f"trees={params['trees_per_step']:2d}, depth={params['max_depth']}, "
                f"lr={params['learning_rate']:.4f}"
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
            f"trees={params['trees_per_step']:2d}, depth={params['max_depth']}, "
            f"lr={params['learning_rate']:.4f}, mcw={params['min_child_weight']:.2f}, "
            f"sub={params['subsample']:.2f}, col={params['colsample_bytree']:.2f}, "
            f"lam={params['reg_lambda']:.2f}{marker}"
        )
        return mean_pr_auc

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # Próba nr 0 = punkt bazowy (gwarantuje, że strojenie nie wypadnie gorzej od baseline)
    study.enqueue_trial(
        {
            "trees_per_step": 10,
            "learning_rate": 0.1,
            "max_depth": 6,
            "min_child_weight": 1.0,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_lambda": 1.0,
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
        f"\n>>> Najlepsze parametry (Val {hp_start_step}-{hp_end_step} Mean Block PR-AUC = "
        f"{best_pr_auc:.4f}): {best_params}"
    )
    return best_model, best_params, best_val_y, best_val_proba, trials_df