"""
Eksperyment dla przyrostowego XGBoosta
(warianty z aktualizacją i zamrożony).

Skrypt kolejno:
    1. ocenia model bazowy z ustalonymi z góry hiperparametrami przy progu 0,5,
    2. stroi hiperparametry biblioteką Optuna w ocenie sekwencyjnej na krokach 17-28
       (średnie PR-AUC z bloków trzykrokowych) i ocenia model ze strojonymi
       hiperparametrami przy progu 0,5,
    3. wyznacza próg maksymalizujący F1 na krokach 29-34 i ocenia model finalny,
    4. ocenia wariant zamrożony z osobno wyznaczonym progiem.
Model w stanie po kroku 34 wraz z progiem, hiperparametrami i liczbą drzew zapisywany
jest do pliku outputs/models/best_xgb_incremental_model.pkl, a wyniki wszystkich
etapów i prób strojenia - do plików CSV w katalogu outputs/metrics.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

from data.prepare_and_save_data import load_processed_data
from evaluation.metrics import find_best_threshold, evaluate_frozen_stage, evaluate_online_stage
from models.incremental_xgboost import IncrementalXGBoost
from training.train_incremental_xgboost import tune_incremental_xgboost

ROOT_DIR = SRC_DIR.parent

HP_START_STEP = 17
HP_END_STEP = 28
HP_BLOCK_SIZE = 3
DEFAULT_THRESHOLD = 0.5
N_TRIALS = 50
VARIANT_NAME = "Online"

def main() -> None:
    """
    Przeprowadza strojenie i ocenę przyrostowego XGBoosta.

    Wariant z aktualizacją oceniany jest w schemacie test-then-train na kopii modelu
    w stanie po kroku 34, dzięki czemu z tego samego stanu można wyznaczyć predykcje
    wariantu zamrożonego. Próg wariantu zamrożonego wyznaczany jest na predykcjach
    modelu w stanie po kroku 28 dla kroków 29-34, wykonanych bez dokładania drzew.
    Dodatkowo wypisywana jest liczba drzew w zespole po kroku 34 i po kroku 49.
    """
    X_train, y_train, X_test, y_test = load_processed_data()
    test_y_ref = y_test.to_numpy()
    test_steps_ref = X_test["time_stamp"].to_numpy()

    train_end_step = int(X_train["time_stamp"].max())
    hp_val_label = f"Val_{HP_START_STEP}_{HP_END_STEP}"
    thresh_val_label = f"Val_{HP_END_STEP + 1}_{train_end_step}"

    mask_thresh = X_train["time_stamp"] > HP_END_STEP
    X_train_thresh = X_train.loc[mask_thresh]
    y_train_thresh = y_train.loc[mask_thresh]

    all_global_results: List[Dict[str, Any]] = []
    all_per_step_dfs: List[pd.DataFrame] = []

    print("\n" + "=" * 75)
    print(
        "STEP 1: Baseline Incremental XGBoost "
        f"(trees_per_step=10, max_depth=6, lr=0.1, Threshold={DEFAULT_THRESHOLD})"
    )
    print("=" * 75)

    baseline_model = IncrementalXGBoost(
        trees_per_step=10,
        max_depth=6,
        learning_rate=0.1,
        random_state=1,
    )
    base_val_y, base_val_proba, base_val_steps = baseline_model.fit_predict_steps(
        X_train, y_train
    )
    base_hp_mask = (base_val_steps >= HP_START_STEP) & (base_val_steps <= HP_END_STEP)

    base_online_y, base_online_proba, base_online_steps = baseline_model.fit_predict_steps(
        X_test, y_test
    )

    assert np.array_equal(test_steps_ref, base_online_steps)
    assert np.array_equal(test_y_ref, base_online_y)
    assert baseline_model.booster_ is not None
    print(
        f"Liczba drzew (Baseline) po kroku {int(test_steps_ref.max())}: "
        f"{baseline_model.booster_.num_boosted_rounds()}"
    )

    step1_global, step1_per_step = evaluate_online_stage(
        stage_prefix="1_Baseline",
        threshold=DEFAULT_THRESHOLD,
        val_y=base_val_y[base_hp_mask],
        val_proba=base_val_proba[base_hp_mask],
        val_label=hp_val_label,
        test_y=base_online_y,
        test_proba=base_online_proba,
        test_steps=base_online_steps,
    )
    all_global_results.extend(step1_global)
    all_per_step_dfs.append(step1_per_step)

    print("\n" + "=" * 75)
    print(
        f"STEP 2: Optuna TPE ({N_TRIALS} prób) na {hp_val_label} "
        f"(Mean PR-AUC po blokach {HP_BLOCK_SIZE}-krokowych)"
    )
    print("=" * 75)

    best_model, best_params, best_val_y, best_val_proba, trials_df = (
        tune_incremental_xgboost(
            X_train=X_train,
            y_train=y_train,
            n_trials=N_TRIALS,
            random_state=1,
            hp_start_step=HP_START_STEP,
            hp_end_step=HP_END_STEP,
            block_size=HP_BLOCK_SIZE,
        )
    )

    frozen_val_y = y_train_thresh.to_numpy()
    frozen_val_proba = best_model.predict_proba(X_train_thresh)[:, 1]

    thresh_y, thresh_proba, _ = best_model.fit_predict_steps(X_train_thresh, y_train_thresh)
    frozen_test_proba = best_model.predict_proba(X_test)[:, 1]

    assert best_model.booster_ is not None
    n_trees_after_train = best_model.booster_.num_boosted_rounds()

    tuned_online_model = best_model.copy()
    tuned_online_y, tuned_online_proba, tuned_online_steps = (
        tuned_online_model.fit_predict_steps(X_test, y_test)
    )

    assert np.array_equal(test_steps_ref, tuned_online_steps)
    assert np.array_equal(test_y_ref, tuned_online_y)
    assert tuned_online_model.booster_ is not None
    print(
        f"Liczba drzew (Tuned) -> po kroku {train_end_step}: {n_trees_after_train} | "
        f"po kroku {int(test_steps_ref.max())}: {tuned_online_model.booster_.num_boosted_rounds()}"
    )

    step2_global, step2_per_step = evaluate_online_stage(
        stage_prefix="2_Tuned",
        threshold=DEFAULT_THRESHOLD,
        val_y=best_val_y,
        val_proba=best_val_proba,
        val_label=hp_val_label,
        test_y=tuned_online_y,
        test_proba=tuned_online_proba,
        test_steps=tuned_online_steps,
    )
    all_global_results.extend(step2_global)
    all_per_step_dfs.append(step2_per_step)

    print("\n" + "=" * 75)
    print(f"STEP 3: Optymalizacja progu decyzyjnego (Max F1 na {thresh_val_label})")
    print("=" * 75)

    best_threshold, best_val_f1 = find_best_threshold(thresh_y, thresh_proba)
    print(
        f"Optymalny próg Online ({thresh_val_label}): "
        f"{best_threshold:.4f} (Val F1 = {best_val_f1:.4f})"
    )

    step3_global, step3_per_step = evaluate_online_stage(
        stage_prefix="3_Final",
        threshold=best_threshold,
        val_y=thresh_y,
        val_proba=thresh_proba,
        val_label=thresh_val_label,
        test_y=tuned_online_y,
        test_proba=tuned_online_proba,
        test_steps=tuned_online_steps,
    )
    all_global_results.extend(step3_global)
    all_per_step_dfs.append(step3_per_step)

    print("\n" + "=" * 75)
    print(f"STEP 4: Incremental Frozen (próg na {thresh_val_label} bez aktualizacji)")
    print("=" * 75)

    frozen_global, frozen_per_step, frozen_threshold, frozen_val_f1 = evaluate_frozen_stage(
        stage_prefix="4_Frozen",
        val_y=frozen_val_y,
        val_proba=frozen_val_proba,
        val_label=thresh_val_label,
        test_y=test_y_ref,
        test_proba=frozen_test_proba,
        test_steps=test_steps_ref,
        default_threshold=DEFAULT_THRESHOLD,
    )
    print(f"Próg Frozen: {frozen_threshold:.4f} (Val F1 = {frozen_val_f1:.4f})")
    all_global_results.extend(frozen_global)
    all_per_step_dfs.append(frozen_per_step)

    # PODSUMOWANIE I ZAPIS
    df_metrics = pd.DataFrame(all_global_results)
    priority_cols = ["step_name", "threshold"]
    cols = priority_cols + [c for c in df_metrics.columns if c not in priority_cols]
    df_metrics = df_metrics[cols]

    df_per_step = pd.concat(all_per_step_dfs, ignore_index=True)

    print(f"\n=== TOP 5 PRÓB OPTUNA ({hp_val_label}, Mean Block PR-AUC) ===")
    print(trials_df.head(5).round(4).to_string(index=False))

    print("\n=== WYNIKI GLOBALNE (WSZYSTKIE ETAPY) ===")
    print(df_metrics.round(4).to_string(index=False))

    print("\n=== WYNIKI KROK PO KROKU — FINALNY MODEL ONLINE (STEP 3, KROKI 35-49) ===")
    print(step3_per_step.round(4).to_string(index=False))

    print("\n=== WYNIKI KROK PO KROKU — INCREMENTAL FROZEN (STEP 4, KROKI 35-49) ===")
    print(frozen_per_step.round(4).to_string(index=False))

    output_models_dir = ROOT_DIR / "outputs" / "models"
    output_models_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_models_dir / "best_xgb_incremental_model.pkl"

    joblib.dump(
        {
            "model": best_model,
            "threshold": best_threshold,
            "best_params": best_params,
            "val_pr_auc": float(trials_df.loc[0, "val_pr_auc"]),
            "val_f1_at_threshold": best_val_f1,
            "n_trees_after_train": n_trees_after_train,
        },
        model_path,
    )

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    output_metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_metrics_dir / "xgb_incremental_metrics.csv"
    per_step_path = output_metrics_dir / "xgb_incremental_per_step.csv"
    trials_path = output_metrics_dir / "xgb_incremental_optuna_trials.csv"

    df_metrics.to_csv(metrics_path, index=False)
    df_per_step.to_csv(per_step_path, index=False)
    trials_df.to_csv(trials_path, index=False)

    print(f"\nZapisano model:         {model_path}")
    print(f"Zapisano metryki:       {metrics_path}")
    print(f"Zapisano per-step:      {per_step_path}")
    print(f"Zapisano próby Optuny:  {trials_path}")


if __name__ == "__main__":
    main()