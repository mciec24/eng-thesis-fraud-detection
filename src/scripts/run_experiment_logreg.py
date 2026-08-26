import sys
import os
import joblib
from pathlib import Path
import json

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

from training.train_logistic_regression import find_best_c_parameter
from data.prepare_and_save_data import load_processed_data
from evaluation.metrics import evaluate_model, get_optimal_threshold 

ROOT_DIR = SRC_DIR.parent

def main():
    X_train, y_train, X_test, y_test = load_processed_data()

    best_model = find_best_c_parameter(X_train, y_train)

    y_train_proba = best_model.predict_proba(X_train)[:, 1]
    optimal_threshold = get_optimal_threshold(y_train, y_train_proba)
    print(f"\nOptimal decision threshold (maximizing F1): {optimal_threshold:.4f}")

    y_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred_custom = (y_proba >= optimal_threshold).astype(int)

    results = evaluate_model(y_true=y_test, y_pred=y_pred_custom, y_proba=y_proba, model_name="Logistic Regression (Custom Threshold)")

    output_models_dir = ROOT_DIR / "outputs" / "models"
    os.makedirs(output_models_dir, exist_ok=True)
    model_path = output_models_dir / "best_lr_model.pkl"
    
    model_artifacts = {
        "model": best_model,
        "threshold": optimal_threshold
    }
    joblib.dump(model_artifacts, model_path)
    print(f"\nModel artifacts (model + threshold) successfully saved to: {model_path}")

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    os.makedirs(output_metrics_dir, exist_ok=True)
    metrics_path = output_metrics_dir / "lr_metrics.json"
    
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Evaluation metrics successfully saved to: {metrics_path}")

if __name__ == "__main__":
    main()