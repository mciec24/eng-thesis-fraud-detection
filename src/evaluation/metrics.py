from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    model_name: str = "Model",
) -> Dict[str, Any]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_proba_arr = np.asarray(y_proba)
    has_both = len(np.unique(y_true_arr)) == 2

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    precision = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    roc_auc = float(roc_auc_score(y_true_arr, y_proba_arr)) if has_both else np.nan
    pr_auc = float(average_precision_score(y_true_arr, y_proba_arr)) if has_both else np.nan

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    # Brak klasy negatywnej -> metryka niezdefiniowana (NaN), a nie 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan

    print(f"\n--- Wyniki dla: {model_name} ---")
    print(f"Accuracy:    {acc:.4f} (Metryka pomocnicza - silne niezbalansowanie klas)")
    print(f"Precision:   {precision:.4f} (Odsetek poprawnie wykrytych wśród oflagowanych jako illicit)")
    print(f"Recall:      {recall:.4f} (Odsetek wykrytych transakcji illicit)")
    print(f"Specificity: {specificity:.4f} | FPR: {fpr:.4f}")
    print(f"F1-Score:    {f1:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"PR-AUC:      {pr_auc:.4f} (Kluczowa metryka)")
    print(f"Confusion Matrix -> TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fpr": fpr,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    threshold: float,
    step_name: str,
) -> Dict[str, Any]:
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)
    y_pred = (y_proba_arr >= threshold).astype(int)

    results = evaluate_model(
        y_true=y_true_arr,
        y_pred=y_pred,
        y_proba=y_proba_arr,
        model_name=step_name,
    )
    results["step_name"] = step_name
    return results


def evaluate_per_step(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    eval_steps: np.ndarray | pd.Series,
    threshold: float,
) -> pd.DataFrame:
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)
    eval_steps_arr = np.asarray(eval_steps)
    y_pred_arr = (y_proba_arr >= threshold).astype(int)

    rows = []
    for step in sorted(np.unique(eval_steps_arr)):
        mask = eval_steps_arr == step
        yt = y_true_arr[mask]
        yp = y_pred_arr[mask]
        yprob = y_proba_arr[mask]
        has_both = len(np.unique(yt)) == 2
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

        rows.append(
            {
                "time_stamp": int(step),
                "n_samples": int(mask.sum()),
                "n_illicit": int(yt.sum()),
                "pr_auc": float(average_precision_score(yt, yprob)) if has_both else np.nan,
                "roc_auc": float(roc_auc_score(yt, yprob)) if has_both else np.nan,
                "f1": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
                "precision": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
                "recall": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    return pd.DataFrame(rows)


def evaluate_stage(
    stage_prefix: str,
    threshold: float,
    val_y: np.ndarray,
    val_proba: np.ndarray,
    frozen_y: np.ndarray,
    frozen_proba: np.ndarray,
    frozen_steps: np.ndarray,
    online_y: np.ndarray,
    online_proba: np.ndarray,
    online_steps: np.ndarray,
    val_label: str = "Val",
    frozen_threshold: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """
    Liczy metryki globalne i krok po kroku dla jednego etapu eksperymentu przyrostowego.
    Jeśli podano frozen_threshold, jest on używany wyłącznie dla gałęzi Test_Frozen;
    w przeciwnym razie obie gałęzie używają parametru threshold.
    """
    resolved_frozen_threshold = (
        float(frozen_threshold) if frozen_threshold is not None else float(threshold)
    )
    resolved_online_threshold = float(threshold)

    res_val = evaluate_predictions(
        val_y, val_proba, resolved_online_threshold, f"{stage_prefix}_{val_label}"
    )
    res_frozen = evaluate_predictions(
        frozen_y, frozen_proba, resolved_frozen_threshold, f"{stage_prefix}_Test_Frozen"
    )
    res_online = evaluate_predictions(
        online_y, online_proba, resolved_online_threshold, f"{stage_prefix}_Test_Online"
    )

    res_val["threshold"] = resolved_online_threshold
    res_frozen["threshold"] = resolved_frozen_threshold
    res_online["threshold"] = resolved_online_threshold

    df_steps_frozen = evaluate_per_step(
        frozen_y, frozen_proba, frozen_steps, resolved_frozen_threshold
    )
    df_steps_frozen.insert(0, "variant", "Frozen")
    df_steps_frozen.insert(0, "stage", stage_prefix)

    df_steps_online = evaluate_per_step(
        online_y, online_proba, online_steps, resolved_online_threshold
    )
    df_steps_online.insert(0, "variant", "Online")
    df_steps_online.insert(0, "stage", stage_prefix)

    stage_per_step = pd.concat([df_steps_frozen, df_steps_online], ignore_index=True)
    return [res_val, res_frozen, res_online], stage_per_step


def evaluate_batch_stage(
    stage_name: str,
    threshold: float,
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    steps: np.ndarray | pd.Series,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Liczy metryki globalne i krok po kroku dla modelu wsadowego (niezależnie od biblioteki ML)."""
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)
    steps_arr = np.asarray(steps)

    global_res = evaluate_predictions(
        y_true=y_true_arr,
        y_proba=y_proba_arr,
        threshold=threshold,
        step_name=stage_name,
    )
    global_res["threshold"] = float(threshold)

    per_step_df = evaluate_per_step(
        y_true=y_true_arr,
        y_proba=y_proba_arr,
        eval_steps=steps_arr,
        threshold=threshold,
    )
    per_step_df.insert(0, "variant", "Batch")
    per_step_df.insert(0, "stage", stage_name)

    return global_res, per_step_df

def evaluate_frozen_stage(
    stage_prefix: str,
    val_y: np.ndarray,
    val_proba: np.ndarray,
    val_label: str,
    test_y: np.ndarray,
    test_proba: np.ndarray,
    test_steps: np.ndarray,
    default_threshold: float = 0.5,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, float, float]:
    """
    Wariant Incremental Frozen (symetryczny do Batch Frozen):
    próg wyznaczany na predykcjach stanu po kroku 28 dla 29-34 (bez aktualizacji),
    test = stan po kroku 34 dla 35-49 (bez aktualizacji).
    """
    frozen_threshold, frozen_val_f1 = find_best_threshold(val_y, val_proba)

    res_val = evaluate_predictions(val_y, val_proba, frozen_threshold, f"{stage_prefix}_{val_label}")
    res_val["threshold"] = float(frozen_threshold)
    results: List[Dict[str, Any]] = [res_val]
    per_step_dfs: List[pd.DataFrame] = []

    for suffix, thr in [("Tuned", default_threshold), ("Final", frozen_threshold)]:
        res, ps = evaluate_batch_stage(
            stage_name=f"{stage_prefix}_{suffix}_Test_Frozen",
            threshold=thr,
            y_true=test_y,
            y_proba=test_proba,
            steps=test_steps,
        )
        ps["stage"] = f"{stage_prefix}_{suffix}"
        ps["variant"] = "Frozen"
        results.append(res)
        per_step_dfs.append(ps)

    return results, pd.concat(per_step_dfs, ignore_index=True), float(frozen_threshold), float(frozen_val_f1)

def evaluate_online_stage(
    stage_prefix: str,
    threshold: float,
    val_y: np.ndarray,
    val_proba: np.ndarray,
    val_label: str,
    test_y: np.ndarray,
    test_proba: np.ndarray,
    test_steps: np.ndarray,
):
    """Metryki dla walidacji (globalnie) i testu Online (globalnie + krok po kroku)."""
    res_val = evaluate_predictions(val_y, val_proba, threshold, f"{stage_prefix}_{val_label}")
    res_val["threshold"] = float(threshold)

    res_test, per_step_df = evaluate_batch_stage(
        stage_name=f"{stage_prefix}_Test_Online",
        threshold=threshold,
        y_true=test_y,
        y_proba=test_proba,
        steps=test_steps,
    )
    # evaluate_batch_stage wpisuje variant="Batch" i stage=pełną nazwę — ujednolicamy
    per_step_df["stage"] = stage_prefix
    per_step_df["variant"] = "Online"
    return [res_val, res_test], per_step_df


def find_best_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
) -> Tuple[float, float]:
    """Wyznacza próg maksymalizujący F1 na niezależnym zbiorze walidacyjnym (OOF lub okno progu)."""
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)

    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, y_proba_arr)
    p, r = precisions[:-1], recalls[:-1]
    f1_scores = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)

    best_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_idx])

    if best_f1 == 0.0:
        warnings.warn(
            "Maksymalne F1 na zbiorze walidacyjnym wyniosło 0.0 — sprawdź predykcje modelu.",
            RuntimeWarning,
            stacklevel=2,
        )

    return float(thresholds[best_idx]), best_f1