"""
Strojenie hiperparametrów wsadowego XGBoosta w czasowej walidacji krzyżowej.
"""

from typing import Any, Dict, List, Tuple
import warnings
import numpy as np
import optuna
from optuna.samplers import TPESampler
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from models.base_models import create_xgboost_pipeline


def find_best_xgboost_parameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    custom_cv: List[Tuple[np.ndarray, ...]],
    n_trials: int = 50,
    random_state: int = 1,
) -> Tuple[Pipeline, Dict[str, Any], pd.DataFrame]:
    """
    Dobiera hiperparametry wsadowego XGBoosta za pomocą biblioteki Optuna.

    Każda próba oceniana jest w podziałach czasowej walidacji krzyżowej: w każdym
    podziale model uczony jest od początku na części uczącej i oceniany na bloku
    walidacyjnym. Kryterium jest średnie PR-AUC z bloków, domyślnie 17-19, 20-22,
    23-25 i 26-28. W każdym podziale model uczony jest z odrębnym ziarnem
    (100 * random_state + numer podziału), co ma znaczenie przy podpróbkowaniu
    obserwacji lub cech. Pierwszą próbą jest konfiguracja bazowa, a próby generujące
    wartości nieskończone lub nieokreślone są odrzucane.

    Args:
        X_train: cechy kroków wykorzystywanych przy strojeniu (domyślnie 1-28).
        y_train: etykiety o tym samym indeksie co X_train.
        custom_cv: podziały zwrócone przez get_temporal_cv_splits; z każdego
            wykorzystywane są indeksy uczące i indeksy pierwszej części walidacyjnej.
        n_trials: liczba prób.
        random_state: ziarno algorytmu TPE i podstawa ziaren podziałów.

    Returns:
        Krotka (niewytrenowany potok z najlepszymi hiperparametrami i ziarnem
        random_state, najlepsze hiperparametry z przedrostkiem model__, ramka danych
        z wynikami wszystkich prób posortowana malejąco według walidacyjnego PR-AUC).

    Raises:
        ValueError: gdy indeksy X_train i y_train się różnią.
        RuntimeError: gdy żadna próba nie zakończyła się poprawnie.
    """
    if not X_train.index.equals(y_train.index):
        raise ValueError("X_train i y_train muszą mieć identyczne indeksy.")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_rows: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        """
        Ocenia jedną konfigurację hiperparametrów zaproponowaną przez Optunę.

        Podziały, w których część ucząca lub walidacyjna nie zawiera transakcji
        nielegalnych, są pomijane z ostrzeżeniem.

        Args:
            trial: bieżąca próba Optuny.

        Returns:
            Średnie walidacyjne PR-AUC z podziałów.

        Raises:
            optuna.TrialPruned: gdy predykcje zawierają wartości nieskończone lub
                nieokreślone.
        """
        params: Dict[str, Any] = {
            "model__n_estimators": trial.suggest_int("model__n_estimators", 50, 500),
            "model__max_depth": trial.suggest_int("model__max_depth", 2, 8),
            "model__learning_rate": trial.suggest_float("model__learning_rate", 0.01, 0.3, log=True),
            "model__min_child_weight": trial.suggest_float("model__min_child_weight", 1.0, 20.0, log=True),
            "model__subsample": trial.suggest_float("model__subsample", 0.6, 1.0),
            "model__colsample_bytree": trial.suggest_float("model__colsample_bytree", 0.4, 1.0),
            "model__reg_lambda": trial.suggest_float("model__reg_lambda", 0.1, 20.0, log=True),
        }

        scores: List[float] = []

        for fold_idx, fold in enumerate(custom_cv):
            train_idx, val_opt_idx = fold[0], fold[1]

            X_f_train, y_f_train = X_train.iloc[train_idx], y_train.iloc[train_idx]
            X_f_val_opt, y_f_val_opt = X_train.iloc[val_opt_idx], y_train.iloc[val_opt_idx]

            if (y_f_train == 1).sum() == 0 or (y_f_val_opt == 1).sum() == 0:
                warnings.warn(
                    f"Pominięto fold {fold_idx} w trialu {trial.number}: brak klasy pozytywnej.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue

            pipeline = create_xgboost_pipeline(
                scale_pos_weight=1.0,
                random_seed=random_state * 100 + fold_idx,
            )
            pipeline.set_params(**params)
            pipeline.fit(X_f_train, y_f_train)

            fold_proba = pipeline.predict_proba(X_f_val_opt)[:, 1]
            if not np.isfinite(fold_proba).all():
                trial_rows.append(
                    {
                        "trial_number": trial.number,
                        "val_pr_auc": np.nan,
                        "status": "DIVERGED",
                        **{k.replace("model__", ""): v for k, v in params.items()},
                    }
                )
                raise optuna.TrialPruned("Non-finite probabilities")

            scores.append(float(average_precision_score(y_f_val_opt, fold_proba)))

        mean_pr_auc = float(np.mean(scores)) if scores else 0.0
        trial_rows.append(
            {
                "trial_number": trial.number,
                "val_pr_auc": mean_pr_auc,
                "status": "COMPLETE",
                **{k.replace("model__", ""): v for k, v in params.items()},
            }
        )

        print(
            f"[{trial.number + 1:02d}/{n_trials}] Val PR-AUC: {mean_pr_auc:.4f} | "
            f"trees={params['model__n_estimators']:3d}, depth={params['model__max_depth']}, "
            f"lr={params['model__learning_rate']:.4f}, mcw={params['model__min_child_weight']:.2f}, "
            f"sub={params['model__subsample']:.2f}, col={params['model__colsample_bytree']:.2f}, "
            f"lam={params['model__reg_lambda']:.2f}"
        )
        return mean_pr_auc

    sampler = TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    study.enqueue_trial(
        {
            "model__n_estimators": 100,
            "model__max_depth": 6,
            "model__learning_rate": 0.1,
            "model__min_child_weight": 1.0,
            "model__subsample": 1.0,
            "model__colsample_bytree": 1.0,
            "model__reg_lambda": 1.0,
        }
    )

    study.optimize(objective, n_trials=n_trials)

    completed_trials = [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed_trials:
        raise RuntimeError("Żadna próba w Optunie nie zakończyła się poprawnie.")

    best_params = study.best_params.copy()
    print(f"\n>>> Najlepszy Val PR-AUC (Temporal CV): {study.best_value:.4f}")
    print(f">>> Najlepsze parametry: {best_params}")

    best_pipeline = create_xgboost_pipeline(scale_pos_weight=1.0, random_seed=random_state)
    best_pipeline.set_params(**best_params)

    trials_df = (
        pd.DataFrame(trial_rows)
        .sort_values(by="val_pr_auc", ascending=False, na_position="last", kind="mergesort")
        .reset_index(drop=True)
    )

    return best_pipeline, best_params, trials_df