import pandas as pd
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score, 
    average_precision_score,
    confusion_matrix
)

def evaluate_model(y_true: pd.Series, y_pred: pd.Series, y_proba: pd.Series, model_name: str = "Model"):
    print(f"\n--- Wyniki dla: {model_name} ---")
    
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)

    cm = confusion_matrix(y_true, y_pred)


    tn = cm[0, 0]  # True Negatives 
    fp = cm[0, 1]  # False Positives
    fn = cm[1, 0]  # False Negatives
    tp = cm[1, 1]  # True Positives 
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    print(f"Accuracy:    {acc:.4f} (Ignoruj we fraudach)")
    print(f"Precision:   {precision:.4f} (Ile % oflagowanych to faktycznie fraud?)")
    print(f"Recall:      {recall:.4f} (Jaki % wszystkich fraudów wykryliśmy?)")
    print(f"Specificity: {specificity:.4f} (Jaki % uczciwych klientów NIE dostał blokady konta?)")
    print(f"F1-Score:    {f1:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"PR-AUC:      {pr_auc:.4f} (Kluczowa metryka!)")
    
    print("\nMacierz błędów (Confusion Matrix):")
    print(f"Prawdziwie legalne (TN): {tn} | Fałszywe alarmy (FP): {fp}")
    print(f"Przegapione fraudy (FN): {fn} | Wykryte fraudy (TP):  {tp}")
    
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }

from sklearn.metrics import precision_recall_curve
import numpy as np
import pandas as pd

def get_optimal_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
        f1_scores = np.nan_to_num(f1_scores, nan=0.0)
    
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    
    return optimal_threshold