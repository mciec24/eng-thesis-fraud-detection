from pathlib import Path
import sys
from typing import Any, Dict, List

import joblib
import pandas as pd
from sklearn.base import clone

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

from data.prepare_and_save_data import load_processed_data
from evaluation.metrics import evaluate_batch_stage, find_best_threshold
from models.base_models import create_logistic_regression_pipeline, get_temporal_cv_splits
from training.train_logistic_regression import find_best_c_parameter

ROOT_DIR = SRC_DIR.parent

HP_END_STEP = 28
DEFAULT_THRESHOLD = 0.5
RANDOM_SEED = 1


def main() -> None:
    X_train, y_train, X_test, y_test = load_processed_data()

    # Deterministyczne sortowanie po czasie (spójność kolejności wierszy z wariantem Incremental)
    X_train = X_train.sort_values("time_stamp", kind="mergesort")
    y_train = y_train.loc[X_train.index]
    X_test = X_test.sort_values("time_stamp", kind="mergesort")
    y_test = y_test.loc[X_test.index]

    y_test_np = y_test.to_numpy()
    steps_test_np = X_test["time_stamp"].to_numpy()
    train_end_step = int(X_train["time_stamp"].max())

    # Ścisła separacja czasowa: 1-28 (HPO CV) oraz 29-34 (strojenie progu F1)
    mask_hp = X_train["time_stamp"] <= HP_END_STEP
    X_train_hp, y_train_hp = X_train.loc[mask_hp], y_train.loc[mask_hp]
    X_val_thresh, y_val_thresh = X_train.loc[~mask_hp], y_train.loc[~mask_hp]

    # 4 foldy na krokach 1-28: (1-16->17-19, 1-19->20-22, 1-22->23-25, 1-25->26-28)
    cv_splits = get_temporal_cv_splits(X_train_hp, n_splits=4, val_splits_steps=[3])

    all_global_results: List[Dict[str, Any]] = []
    all_per_step_dfs: List[pd.DataFrame] = []

    # =========================================================================
    # STEP 1: Baseline (domyślne C=1.0, próg = 0.5)
    # =========================================================================
    print("\n" + "=" * 65)
    print(f"STEP 1: Batch Baseline LogReg (C=1.0, Threshold={DEFAULT_THRESHOLD})")
    print("=" * 65)

    baseline_model = create_logistic_regression_pipeline(random_seed=RANDOM_SEED)
    baseline_model.fit(X_train, y_train)
    base_proba_np = baseline_model.predict_proba(X_test)[:, 1]

    res_step1, ps_step1 = evaluate_batch_stage(
        stage_name="1_Batch_Baseline",
        threshold=DEFAULT_THRESHOLD,
        y_true=y_test_np,
        y_proba=base_proba_np,
        steps=steps_test_np,
    )
    all_global_results.append(res_step1)
    all_per_step_dfs.append(ps_step1)

    # =========================================================================
    # STEP 2: Optymalizacja C (Temporal CV na krokach 1-28, PR-AUC, próg = 0.5)
    # =========================================================================
    print("\n" + "=" * 65)
    print(
        f"STEP 2: Batch Tuned LogReg (GridSearchCV C na 1-{HP_END_STEP}, "
        f"Threshold={DEFAULT_THRESHOLD})"
    )
    print("=" * 65)

    best_model_unfitted, grid_df = find_best_c_parameter(
        X_train_hp, y_train_hp, cv_splits, random_seed=RANDOM_SEED
    )
    best_c = best_model_unfitted.get_params()["model__C"]
    best_val_pr_auc = float(grid_df.loc[0, "val_pr_auc"])
    print(
        f"\n>>> Najlepszy parametr C (Temporal CV 1-{HP_END_STEP} Mean Block PR-AUC = "
        f"{best_val_pr_auc:.4f}): {best_c}"
    )

    # Finalny refit na pełnych krokach 1-34
    best_model = clone(best_model_unfitted)
    best_model.fit(X_train, y_train)

    # Predykcje na X_test liczymy raz dla best_model i wykorzystujemy też w Step 3
    tuned_proba_np = best_model.predict_proba(X_test)[:, 1]

    res_step2, ps_step2 = evaluate_batch_stage(
        stage_name="2_Batch_Tuned",
        threshold=DEFAULT_THRESHOLD,
        y_true=y_test_np,
        y_proba=tuned_proba_np,
        steps=steps_test_np,
    )
    all_global_results.append(res_step2)
    all_per_step_dfs.append(ps_step2)

    # =========================================================================
    # STEP 3: Optymalizacja progu decyzyjnego (refit 1-28 -> predykcje 29-34)
    # =========================================================================
    print("\n" + "=" * 65)
    print(
        f"STEP 3: Batch Final LogReg "
        f"(Optymalizacja progu na Val {HP_END_STEP + 1}-{train_end_step}, Max F1)"
    )
    print("=" * 65)

    thresh_model = clone(best_model_unfitted)
    thresh_model.fit(X_train_hp, y_train_hp)
    val_thresh_proba = thresh_model.predict_proba(X_val_thresh)[:, 1]

    optimal_threshold, best_val_f1 = find_best_threshold(
        y_val_thresh.to_numpy(), val_thresh_proba
    )
    print(
        f"Optymalny próg (Val {HP_END_STEP + 1}-{train_end_step}): "
        f"{optimal_threshold:.4f} (Val F1 = {best_val_f1:.4f})"
    )

    res_step3, ps_step3 = evaluate_batch_stage(
        stage_name="3_Batch_Final",
        threshold=optimal_threshold,
        y_true=y_test_np,
        y_proba=tuned_proba_np,
        steps=steps_test_np,
    )
    all_global_results.append(res_step3)
    all_per_step_dfs.append(ps_step3)

    # =========================================================================
    # PODSUMOWANIE I ZAPIS DO OSOBNYCH PLIKÓW BATCH
    # =========================================================================
    df_metrics = pd.DataFrame(all_global_results)
    priority_cols = ["step_name", "threshold"]
    cols = priority_cols + [c for c in df_metrics.columns if c not in priority_cols]
    df_metrics = df_metrics[cols]

    df_per_step = pd.concat(all_per_step_dfs, ignore_index=True)

    print("\n=== WYNIKI GRID SEARCH — BATCH LOGREG (TEMPORAL CV 1-28) ===")
    print(grid_df.round(4).to_string(index=False))

    print("\n=== WYNIKI GLOBALNE — BATCH LOGREG (KROKI 35-49) ===")
    print(df_metrics.round(4).to_string(index=False))

    print("\n=== WYNIKI KROK PO KROKU — FINALNY MODEL BATCH (STEP 3, KROKI 35-49) ===")
    print(ps_step3.round(4).to_string(index=False))

    output_models_dir = ROOT_DIR / "outputs" / "models"
    output_models_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_models_dir / "best_lr_batch_model.pkl"
    joblib.dump(
        {
            "model": best_model,
            "threshold": optimal_threshold,
            "best_c": best_c,
            "val_pr_auc": best_val_pr_auc,
            "val_f1_at_threshold": best_val_f1,
        },
        model_path,
    )

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    output_metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_metrics_dir / "lr_batch_metrics.csv"
    per_step_path = output_metrics_dir / "lr_batch_per_step.csv"
    grid_path = output_metrics_dir / "lr_batch_grid_search.csv"

    df_metrics.to_csv(metrics_path, index=False)
    df_per_step.to_csv(per_step_path, index=False)
    grid_df.to_csv(grid_path, index=False)

    print(f"\nZapisano model:       {model_path}")
    print(f"Zapisano metryki:     {metrics_path}")
    print(f"Zapisano per-step:    {per_step_path}")
    print(f"Zapisano grid search: {grid_path}")


if __name__ == "__main__":
    main()