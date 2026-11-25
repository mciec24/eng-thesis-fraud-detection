from pathlib import Path
import sys
from typing import Any, Dict, List
import warnings

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

from data.prepare_and_save_data import load_processed_data
from evaluation.metrics import evaluate_batch_stage, evaluate_predictions, find_best_threshold
from models.base_models import create_xgboost_pipeline
from training.retrain_batch import retrain_predict_steps

ROOT_DIR = SRC_DIR.parent

HP_END_STEP = 28
DEFAULT_THRESHOLD = 0.5
RANDOM_SEED = 1
WINDOW_SIZE = None  # None = okno rosnące; np. 10 = okno przesuwne z 10 ostatnich kroków
VARIANT_NAME = "Retrained"


def main() -> None:
    # Hiperparametry bierzemy z wyniku run_experiment_xgb_batch.py (Optuna, Temporal CV 1-28),
    # żeby wariant Retrained miał dokładnie tę samą konfigurację co Batch.
    batch_bundle_path = ROOT_DIR / "outputs" / "models" / "best_xgb_batch_model.pkl"
    if not batch_bundle_path.exists():
        raise FileNotFoundError(
            f"Brak {batch_bundle_path}. Najpierw uruchom skrypt wsadowego XGBoosta."
        )
    batch_bundle = joblib.load(batch_bundle_path)
    best_params = batch_bundle["best_params"]  # klucze z prefiksem "model__"
    batch_frozen_model = batch_bundle["model"]  # model wsadowy wytrenowany na 1-34

    X_train, y_train, X_test, y_test = load_processed_data()

    # Identyczne sortowanie jak w skrypcie wsadowym i wariancie Incremental
    X_train = X_train.sort_values("time_stamp", kind="mergesort")
    y_train = y_train.loc[X_train.index]
    X_test = X_test.sort_values("time_stamp", kind="mergesort")
    y_test = y_test.loc[X_test.index]

    y_test_np = y_test.to_numpy()
    steps_test_np = X_test["time_stamp"].to_numpy()
    train_end_step = int(X_train["time_stamp"].max())
    thresh_val_label = f"Val_{HP_END_STEP + 1}_{train_end_step}"
    window_label = "expanding" if WINDOW_SIZE is None else f"sliding_{WINDOW_SIZE}"

    mask_hp = X_train["time_stamp"] <= HP_END_STEP
    X_train_hp, y_train_hp = X_train.loc[mask_hp], y_train.loc[mask_hp]
    X_val_thresh, y_val_thresh = X_train.loc[~mask_hp], y_train.loc[~mask_hp]

    # Ta sama konstrukcja co best_model_unfitted w skrypcie wsadowym (scale_pos_weight=1, ten sam seed)
    estimator = create_xgboost_pipeline(
        scale_pos_weight=1.0, random_seed=RANDOM_SEED
    ).set_params(**best_params)

    all_global_results: List[Dict[str, Any]] = []
    all_per_step_dfs: List[pd.DataFrame] = []

    # =========================================================================
    # PRÓG: retraining na oknie 29-34 (fit na 1..t-1 -> predykcja t)
    # Symetrycznie do progu w wariancie Online (test-then-train na 29-34).
    # =========================================================================
    print("\n" + "=" * 75)
    print(f"Batch Retrained XGBoost (okno={window_label}) — dobór progu na {thresh_val_label}")
    print(f"Parametry: {best_params}")
    print("=" * 75)

    val_y, val_proba, _ = retrain_predict_steps(
        estimator, X_train_hp, y_train_hp, X_val_thresh, y_val_thresh,
        window_size=WINDOW_SIZE,
    )
    optimal_threshold, best_val_f1 = find_best_threshold(val_y, val_proba)
    print(
        f"Optymalny próg Retrained ({thresh_val_label}): "
        f"{optimal_threshold:.4f} (Val F1 = {best_val_f1:.4f})"
    )

    res_val = evaluate_predictions(
        val_y, val_proba, optimal_threshold, f"3_Batch_{VARIANT_NAME}_{thresh_val_label}"
    )
    res_val["threshold"] = float(optimal_threshold)
    all_global_results.append(res_val)

    # =========================================================================
    # TEST: retraining na krokach 35-49 (fit na 1..t-1 -> predykcja t)
    # =========================================================================
    print("\n" + "=" * 75)
    print("Batch Retrained XGBoost — predykcje na krokach testowych")
    print("=" * 75)

    test_y, test_proba, test_steps = retrain_predict_steps(
        estimator, X_train, y_train, X_test, y_test, window_size=WINDOW_SIZE,
    )

    assert np.array_equal(steps_test_np, test_steps)
    assert np.array_equal(y_test_np, test_y)

    # Kontrola spójności: krok 35 przewiduje model trenowany na 1-34,
    # czyli powinien dać te same prawdopodobieństwa co model wsadowy.
    if WINDOW_SIZE is None:
        first_mask = test_steps == test_steps[0]
        frozen_first = batch_frozen_model.predict_proba(X_test.loc[first_mask])[:, 1]
        if not np.allclose(frozen_first, test_proba[first_mask], atol=1e-6):
            warnings.warn(
                "Predykcje Retrained dla pierwszego kroku testowego różnią się od modelu "
                "Batch (1-34) — sprawdź, czy dane, parametry i seed są identyczne.",
                RuntimeWarning,
            )
        else:
            print(f"\n[OK] Krok {int(test_steps[0])}: Retrained == Batch (1-34).")

    for stage_name, threshold in [
        (f"2_Batch_{VARIANT_NAME}_Tuned", DEFAULT_THRESHOLD),
        (f"3_Batch_{VARIANT_NAME}_Final", optimal_threshold),
    ]:
        global_res, per_step_df = evaluate_batch_stage(
            stage_name=stage_name,
            threshold=threshold,
            y_true=test_y,
            y_proba=test_proba,
            steps=test_steps,
        )
        per_step_df["variant"] = VARIANT_NAME
        all_global_results.append(global_res)
        all_per_step_dfs.append(per_step_df)

    # =========================================================================
    # PODSUMOWANIE I ZAPIS
    # =========================================================================
    df_metrics = pd.DataFrame(all_global_results)
    df_metrics["window"] = window_label
    priority_cols = ["step_name", "threshold"]
    cols = priority_cols + [c for c in df_metrics.columns if c not in priority_cols]
    df_metrics = df_metrics[cols]

    df_per_step = pd.concat(all_per_step_dfs, ignore_index=True)

    print("\n=== WYNIKI GLOBALNE — BATCH RETRAINED XGBOOST ===")
    print(df_metrics.round(4).to_string(index=False))

    print("\n=== WYNIKI KROK PO KROKU — BATCH RETRAINED (FINAL, KROKI 35-49) ===")
    print(all_per_step_dfs[-1].round(4).to_string(index=False))

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    output_metrics_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if WINDOW_SIZE is None else f"_w{WINDOW_SIZE}"
    metrics_path = output_metrics_dir / f"xgb_batch_retrained{suffix}_metrics.csv"
    per_step_path = output_metrics_dir / f"xgb_batch_retrained{suffix}_per_step.csv"

    df_metrics.to_csv(metrics_path, index=False)
    df_per_step.to_csv(per_step_path, index=False)

    print(f"\nZapisano metryki:  {metrics_path}")
    print(f"Zapisano per-step: {per_step_path}")


if __name__ == "__main__":
    main()