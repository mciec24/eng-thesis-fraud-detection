"""
Miary jakości i dobór progu decyzyjnego wspólne dla wszystkich algorytmów i wariantów.

Moduł oblicza miary globalne i krok po kroku na podstawie etykiet i prawdopodobieństw
klasy nielegalnej, niezależnie od biblioteki, w której zaimplementowano model, oraz
wyznacza próg maksymalizujący miarę F1. Klasa pozytywna (1) oznacza transakcję
nielegalną.
"""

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
    """
    Oblicza miary jakości klasyfikacji i wypisuje je w konsoli.

    Miary zależne od progu (accuracy, precyzja, czułość, swoistość, FPR, F1 i macierz
    pomyłek) liczone są na podstawie y_pred, a PR-AUC (average precision) i ROC-AUC -
    na podstawie y_proba. Jeśli y_true zawiera tylko jedną klasę, PR-AUC i ROC-AUC
    są niezdefiniowane (NaN); swoistość i FPR mają wartość NaN, gdy brak przykładów
    klasy negatywnej.

    Args:
        y_true: prawdziwe etykiety (1 - nielegalna, 0 - legalna).
        y_pred: etykiety przewidziane przez model po zastosowaniu progu.
        y_proba: prawdopodobieństwa klasy nielegalnej.
        model_name: nazwa wypisywana w nagłówku wyników.

    Returns:
        Słownik z miarami: accuracy, precision, recall, specificity, fpr, f1, roc_auc,
        pr_auc oraz elementami macierzy pomyłek tn, fp, fn i tp.
    """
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
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan

    print(f"\n--- Wyniki dla: {model_name} ---")
    print(f"Accuracy:    {acc:.4f} ")
    print(f"Precision:   {precision:.4f} (Odsetek poprawnie wykrytych wśród oflagowanych jako illicit)")
    print(f"Recall:      {recall:.4f} (Odsetek wykrytych transakcji illicit)")
    print(f"Specificity: {specificity:.4f} | FPR: {fpr:.4f}")
    print(f"F1-Score:    {f1:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"PR-AUC:      {pr_auc:.4f}")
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
    """
    Zamienia prawdopodobieństwa na etykiety za pomocą progu i oblicza miary jakości.

    Transakcja jest klasyfikowana jako nielegalna, gdy prawdopodobieństwo jest większe
    lub równe progowi.

    Args:
        y_true: prawdziwe etykiety.
        y_proba: prawdopodobieństwa klasy nielegalnej.
        threshold: próg decyzyjny.
        step_name: nazwa etapu eksperymentu zapisywana w wynikach.

    Returns:
        Słownik zwracany przez evaluate_model uzupełniony o klucz step_name.
    """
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
    """
    Oblicza miary jakości osobno dla każdego kroku czasowego.

    Args:
        y_true: prawdziwe etykiety.
        y_proba: prawdopodobieństwa klasy nielegalnej.
        eval_steps: krok czasowy każdej predykcji.
        threshold: próg decyzyjny.

    Returns:
        Ramka danych z jednym wierszem na krok czasowy i kolumnami time_stamp,
        n_samples, n_illicit, pr_auc, roc_auc, f1, precision, recall, tn, fp, fn i tp.
        PR-AUC i ROC-AUC mają wartość NaN w krokach, w których występuje tylko jedna
        klasa.
    """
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



def evaluate_batch_stage(
    stage_name: str,
    threshold: float,
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
    steps: np.ndarray | pd.Series,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Oblicza miary globalne i krok po kroku dla jednego etapu eksperymentu.

    Funkcja nie zależy od biblioteki, w której zaimplementowano model - przyjmuje
    wyłącznie etykiety, prawdopodobieństwa i kroki czasowe. Wykorzystywana jest
    bezpośrednio dla wariantów wsadowych oraz pośrednio przez evaluate_frozen_stage
    i evaluate_online_stage.

    Args:
        stage_name: nazwa etapu zapisywana w wynikach.
        threshold: próg decyzyjny.
        y_true: prawdziwe etykiety.
        y_proba: prawdopodobieństwa klasy nielegalnej.
        steps: krok czasowy każdej predykcji.

    Returns:
        Krotka (wyniki globalne, wyniki krok po kroku). Wyniki globalne to słownik
        z evaluate_predictions uzupełniony o próg, a wyniki krok po kroku to ramka danych
        z evaluate_per_step z dodatkowymi kolumnami stage i variant.
    """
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
    Ocenia przyrostowy wariant zamrożony i wyznacza dla niego próg decyzyjny.

    Próg wyznaczany jest na predykcjach modelu w stanie po kroku 28 dla kroków 29-34,
    wykonanych bez aktualizacji wag, a ocena testowa dotyczy predykcji modelu w stanie
    po kroku 34 dla kroków 35-49, również bez aktualizacji. Zbiór testowy oceniany jest
    dwukrotnie: z progiem domyślnym (etap "Tuned") i z wyznaczonym progiem (etap "Final").

    Args:
        stage_prefix: przedrostek nazw etapów zapisywanych w wynikach.
        val_y: etykiety kroków 29-34.
        val_proba: prawdopodobieństwa dla kroków 29-34.
        val_label: nazwa zbioru walidacyjnego zapisywana w wynikach.
        test_y: etykiety kroków testowych.
        test_proba: prawdopodobieństwa dla kroków testowych.
        test_steps: krok czasowy każdej predykcji testowej.
        default_threshold: próg domyślny używany w etapie "Tuned".

    Returns:
        Krotka (lista wyników globalnych, wyniki krok po kroku, wyznaczony próg,
        F1 na zbiorze walidacyjnym). Lista zawiera kolejno wyniki walidacyjne oraz
        wyniki testowe z progiem domyślnym i z wyznaczonym progiem.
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
    """
    Ocenia przyrostowy wariant z aktualizacją dla zadanego progu.

    Predykcje pochodzą ze schematu test-then-train: każdy krok jest przewidywany przed
    aktualizacją modelu na jego etykietach.

    Args:
        stage_prefix: przedrostek nazw etapów zapisywanych w wynikach.
        threshold: próg decyzyjny.
        val_y: etykiety zbioru walidacyjnego.
        val_proba: prawdopodobieństwa dla zbioru walidacyjnego.
        val_label: nazwa zbioru walidacyjnego zapisywana w wynikach.
        test_y: etykiety kroków testowych.
        test_proba: prawdopodobieństwa dla kroków testowych.
        test_steps: krok czasowy każdej predykcji testowej.

    Returns:
        Krotka (lista wyników globalnych, wyniki krok po kroku). Lista zawiera kolejno
        wyniki walidacyjne i testowe.
    """

    res_val = evaluate_predictions(val_y, val_proba, threshold, f"{stage_prefix}_{val_label}")
    res_val["threshold"] = float(threshold)

    res_test, per_step_df = evaluate_batch_stage(
        stage_name=f"{stage_prefix}_Test_Online",
        threshold=threshold,
        y_true=test_y,
        y_proba=test_proba,
        steps=test_steps,
    )

    per_step_df["stage"] = stage_prefix
    per_step_df["variant"] = "Online"
    return [res_val, res_test], per_step_df


def find_best_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
) -> Tuple[float, float]:
    """
    Wyznacza próg decyzyjny maksymalizujący miarę F1.

    Na podstawie krzywej precyzja-czułość obliczana jest wartość F1 dla każdego
    możliwego progu i wybierany jest próg o największej wartości F1. Ostatni punkt
    krzywej jest pomijany, ponieważ nie odpowiada mu żaden próg. Gdy maksymalne F1
    wynosi 0, zgłaszane jest ostrzeżenie.

    Args:
        y_true: prawdziwe etykiety.
        y_proba: prawdopodobieństwa klasy nielegalnej.

    Returns:
        Krotka (próg, F1 osiągnięte dla tego progu).
    """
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