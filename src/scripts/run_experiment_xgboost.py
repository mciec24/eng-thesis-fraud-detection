import sys
import os
import joblib
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.base import clone

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

from models.base_models import create_xgboost_pipeline, get_temporal_cv_splits
from training.train_xgboost import find_best_xgboost_parameters
from data.prepare_and_save_data import load_processed_data
from evaluation.metrics import evaluate_model, get_optimal_threshold 

ROOT_DIR = SRC_DIR.parent
def get_temporal_oof_predictions(estimator, X, y, cv_splits, is_xgboost=False):
    oof_y_true, oof_y_proba = [], []
    
    for train_idx, val_idx in cv_splits:
        X_train_f, y_train_f = X.iloc[train_idx], y.iloc[train_idx]
        X_val_f, y_val_f = X.iloc[val_idx], y.iloc[val_idx]
        
        model = clone(estimator)

        if is_xgboost and hasattr(model.named_steps.get('model'), 'scale_pos_weight'):
            pos_count = (y_train_f == 1).sum()
            scale_weight = (y_train_f == 0).sum() / pos_count if pos_count > 0 else 1.0
            model.named_steps['model'].set_params(scale_pos_weight=scale_weight)
            
        model.fit(X_train_f, y_train_f)
        probas = model.predict_proba(X_val_f)[:, 1]
        
        oof_y_true.extend(y_val_f)
        oof_y_proba.extend(probas)
        
    return pd.Series(oof_y_true), np.array(oof_y_proba)

def main():
    X_train, y_train, X_test, y_test = load_processed_data()

    neg_class_count = (y_train == 0).sum()
    pos_class_count = (y_train == 1).sum()
    scale_weight = neg_class_count / pos_class_count

    print("\n" + "="*60)
    print("STEP 1: Baseline XGBoost (Default Params, Threshold=0.5)")
    print("="*60)
    
    baseline_model = create_xgboost_pipeline(scale_pos_weight=scale_weight, random_seed=1)
    baseline_model.fit(X_train, y_train)
    
    y_proba_step1 = baseline_model.predict_proba(X_test)[:, 1]
    y_pred_step1 = (y_proba_step1 >= 0.5).astype(int)
    results_step1 = evaluate_model(y_true=y_test, y_pred=y_pred_step1, y_proba=y_proba_step1, model_name="Step 1: Baseline XGB")

    print("\n" + "="*60)
    print("STEP 2: Optimized XGBoost (via Optuna), Default Threshold=0.5")
    print("="*60)
    
    best_model = find_best_xgboost_parameters(X_train, y_train, n_trials=30)
    
    y_proba_step2 = best_model.predict_proba(X_test)[:, 1]
    y_pred_step2 = (y_proba_step2 >= 0.5).astype(int)
    results_step2 = evaluate_model(y_true=y_test, y_pred=y_pred_step2, y_proba=y_proba_step2, model_name="Step 2: Optimized XGB")

    print("\n" + "="*60)
    print("STEP 3: Optimized XGBoost + Optimized Threshold (OOF Validation)")
    print("="*60)

    
    threshold_model = create_xgboost_pipeline(scale_pos_weight=scale_weight, random_seed=1)
    threshold_model.set_params(**best_model.get_params())

    cv_splits = get_temporal_cv_splits(X_train)
    
    oof_y_true, oof_proba = get_temporal_oof_predictions(threshold_model, X_train, y_train, cv_splits, is_xgboost=True)

    optimal_threshold = get_optimal_threshold(oof_y_true, oof_proba)
    print(f"\nCalculated optimal decision threshold (OOF): {optimal_threshold:.4f}\n")

    y_pred_step3 = (y_proba_step2 >= optimal_threshold).astype(int)
    results_step3 = evaluate_model(y_true=y_test, y_pred=y_pred_step3, y_proba=y_proba_step2, model_name="Step 3: Optimized XGB Business Logic")
    
    output_models_dir = ROOT_DIR / "outputs" / "models"
    os.makedirs(output_models_dir, exist_ok=True)
    model_path = output_models_dir / "best_xgb_model.pkl"
    joblib.dump({"model": best_model, "threshold": optimal_threshold}, model_path)

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    os.makedirs(output_metrics_dir, exist_ok=True)
    metrics_path = output_metrics_dir / "xgb_incremental_metrics.csv"
    
    results_step1["step_name"] = "1_Baseline_XGB"
    results_step2["step_name"] = "2_Optimized_XGB"
    results_step3["step_name"] = "3_Optimized_XGB_and_Threshold"

    df_metrics = pd.DataFrame([results_step1, results_step2, results_step3])
    cols = ['step_name'] + [col for col in df_metrics.columns if col != 'step_name']
    df_metrics[cols].to_csv(metrics_path, index=False)
    print(f"[INFO] Incremental metrics successfully saved to CSV.")

if __name__ == "__main__":
    main()