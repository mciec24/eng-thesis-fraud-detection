"""
Ocena wszystkich algorytmów i wariantów w wielu przebiegach z różnymi ziarnami.

Skrypt wczytuje hiperparametry wybrane podczas strojenia (katalog outputs/models),
dla każdego ziarna uruchamia wybrane warianty, wyznacza próg na krokach 29-34
i ocenia modele na krokach 35-49, również osobno dla kroków 35-42 i 43-49. Wyniki
pojedynczych przebiegów, wyniki krok po kroku i podsumowania (średnia, odchylenie
standardowe, odsetek przebiegów w przedziale średnia ± 1 odchylenie) zapisywane są
w katalogu outputs/metrics.

Przykład:
    python3 src/scripts/evaluate_multiseed.py --seeds $(seq 2 21)
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
import torch

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")

from data.data_gnn import load_processed_data_graphsage
from data.prepare_and_save_data import load_processed_data
from evaluation.metrics import evaluate_batch_stage, find_best_threshold
from models.base_models import create_logistic_regression_pipeline, create_xgboost_pipeline
from training.graph_utils import build_step_subgraphs, extract_subgraph, predict_range_steps
from models.incremental_graphsage import IncrementalGraphSAGE
from models.incremental_logreg import IncrementalLogReg
from models.incremental_xgboost import IncrementalXGBoost
from training.retrain_batch import retrain_predict_steps
from training.train_graphsage import fit_graphsage, retrain_predict_graph_steps

ROOT_DIR = SRC_DIR.parent
MODELS_DIR = ROOT_DIR / "outputs" / "models"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"

HP_END_STEP = 28
TRAIN_END_STEP = 34
TEST_START_STEP = 35
TEST_END_STEP = 49
SHIFT_STEP = 43

RunOutput = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
MultiRunOutput = Dict[str, RunOutput]

VARIANT_NAMES = {"batch": "Batch", "retrained": "Retrained", "online": "Online", "frozen": "Frozen"}

# Warianty deterministyczne (L-BFGS bez losowości): każde ziarno daje identyczny wynik,
# dlatego liczone są tylko raz, na pierwszym ziarnie z listy.
DETERMINISTIC_JOBS = {("LogReg", "Batch"), ("LogReg", "Retrained")}


def check_step35(frozen_proba: np.ndarray, online_proba: np.ndarray, steps: np.ndarray,
                 tag: str, atol: float) -> None:
    """
    Sprawdza, czy warianty Frozen i Online dają te same predykcje dla kroku 35.

    Oba warianty przewidują krok 35 modelem w stanie po kroku 34, więc ich predykcje
    powinny być równe. Rozbieżność oznacza błąd w przygotowaniu wariantu zamrożonego
    i jest zgłaszana jako ostrzeżenie.

    Args:
        frozen_proba: prawdopodobieństwa wariantu Frozen na krokach testowych.
        online_proba: prawdopodobieństwa wariantu Online na krokach testowych.
        steps: krok czasowy każdej predykcji.
        tag: nazwa algorytmu wypisywana w ostrzeżeniu.
        atol: dopuszczalna różnica bezwzględna (większa dla obliczeń na karcie
            graficznej).
    """
    first = steps == TEST_START_STEP
    if not np.allclose(frozen_proba[first], online_proba[first], atol=atol):
        max_diff = float(np.max(np.abs(frozen_proba[first] - online_proba[first])))
        warnings.warn(
            f"[{tag}] Krok {TEST_START_STEP}: Frozen != Online (max diff = {max_diff:.2e}). "
            "Sprawdź, czy predykcje Frozen liczone są na stanie po kroku 34.",
            RuntimeWarning,
        )


# MODELE TABELARYCZNE (LogReg, XGBoost)
def run_tabular_batch(estimator: BaseEstimator, X_train, y_train, X_test, y_test) -> RunOutput:
    """
    Przeprowadza przebieg wariantu wsadowego statycznego dla modelu tablicowego.

    Model uczony na krokach 1-28 wyznacza predykcje dla kroków 29-34, na których
    dobierany jest próg, a model uczony na krokach 1-34 wyznacza bez aktualizacji
    predykcje testowe dla kroków 35-49.

    Args:
        estimator: niewytrenowany potok scikit-learn, klonowany przed każdym uczeniem.
        X_train: cechy kroków 1-34.
        y_train: etykiety kroków 1-34.
        X_test: cechy kroków 35-49.
        y_test: etykiety kroków 35-49.

    Returns:
        Krotka (etykiety 29-34, prawdopodobieństwa 29-34, etykiety testowe,
        prawdopodobieństwa testowe, kroki czasowe predykcji testowych).
    """
    mask = X_train["time_stamp"] <= HP_END_STEP
    thr_model = clone(estimator).fit(X_train.loc[mask], y_train.loc[mask])
    thr_proba = thr_model.predict_proba(X_train.loc[~mask])[:, 1]
    final_model = clone(estimator).fit(X_train, y_train)
    test_proba = final_model.predict_proba(X_test)[:, 1]
    return (
        y_train.loc[~mask].to_numpy(), thr_proba,
        y_test.to_numpy(), test_proba, X_test["time_stamp"].to_numpy(),
    )


def run_tabular_retrained(estimator: BaseEstimator, X_train, y_train, X_test, y_test) -> RunOutput:
    """
    Przeprowadza przebieg wariantu z ponownym trenowaniem dla modelu tablicowego.

    Przed każdym krokiem t model uczony jest od początku na krokach 1, ..., t-1.
    Predykcje z kroków 29-34 służą do doboru progu, a z kroków 35-49 do oceny.

    Args:
        estimator: niewytrenowany potok scikit-learn.
        X_train: cechy kroków 1-34.
        y_train: etykiety kroków 1-34.
        X_test: cechy kroków 35-49.
        y_test: etykiety kroków 35-49.

    Returns:
        Krotka w formacie zwracanym przez run_tabular_batch.
    """
    mask = X_train["time_stamp"] <= HP_END_STEP
    thr_y, thr_proba, _ = retrain_predict_steps(
        estimator, X_train.loc[mask], y_train.loc[mask],
        X_train.loc[~mask], y_train.loc[~mask], verbose=False,
    )
    test_y, test_proba, test_steps = retrain_predict_steps(
        estimator, X_train, y_train, X_test, y_test, verbose=False,
    )
    return thr_y, thr_proba, test_y, test_proba, test_steps


def run_tabular_incremental(model, X_train, y_train, X_test, y_test, tag: str) -> MultiRunOutput:
    """
    Przeprowadza jeden przebieg modelu przyrostowego dla wariantów Online i Frozen.

    Model przechodzi kroki 1-28 w schemacie test-then-train. Wariant Frozen dobiera
    próg na predykcjach dla kroków 29-34 wyznaczonych modelem w stanie po kroku 28,
    a kroki 35-49 przewiduje modelem w stanie po kroku 34, w obu przypadkach bez
    aktualizacji. Wariant Online kontynuuje cykl test-then-train na krokach 29-34
    (próg), a następnie, na kopii modelu, na krokach 35-49 (test). Na końcu sprawdzana
    jest zgodność obu wariantów dla kroku 35.

    Args:
        model: niewytrenowany model przyrostowy (IncrementalLogReg lub
            IncrementalXGBoost).
        X_train: cechy kroków 1-34.
        y_train: etykiety kroków 1-34.
        X_test: cechy kroków 35-49.
        y_test: etykiety kroków 35-49.
        tag: nazwa algorytmu wypisywana w komunikatach kontrolnych.

    Returns:
        Słownik z kluczami "Online" i "Frozen"; wartości to krotki w formacie
        zwracanym przez run_tabular_batch.
    """
    mask = X_train["time_stamp"] <= HP_END_STEP
    X_thr, y_thr = X_train.loc[~mask], y_train.loc[~mask]

    model.fit_predict_steps(X_train.loc[mask], y_train.loc[mask])

    frozen_thr_y = y_thr.to_numpy()
    frozen_thr_proba = model.predict_proba(X_thr)[:, 1]

    thr_y, thr_proba, _ = model.fit_predict_steps(X_thr, y_thr)

    test_y_ref = y_test.to_numpy()
    test_steps_ref = X_test["time_stamp"].to_numpy()
    frozen_test_proba = model.predict_proba(X_test)[:, 1]

    test_y, test_proba, test_steps = model.copy().fit_predict_steps(X_test, y_test)

    assert np.array_equal(test_y, test_y_ref)
    assert np.array_equal(test_steps, test_steps_ref)
    check_step35(frozen_test_proba, test_proba, test_steps, tag, atol=1e-8)

    return {
        "Online": (thr_y, thr_proba, test_y, test_proba, test_steps),
        "Frozen": (frozen_thr_y, frozen_thr_proba, test_y_ref, frozen_test_proba, test_steps_ref),
    }


# GRAPHSAGE
def run_gnn_batch(ctx: Dict[str, Any], seed: int) -> RunOutput:
    """
    Przeprowadza przebieg wariantu wsadowego statycznego dla GraphSAGE.

    Sieć uczona na podgrafie kroków 1-28 wyznacza predykcje dla kroków 29-34 (próg),
    a sieć uczona na podgrafie kroków 1-34 - predykcje testowe dla kroków 35-49.
    Każdy krok przewidywany jest na podstawie własnego podgrafu.

    Args:
        ctx: kontekst zwrócony przez load_gnn_context.
        seed: ziarno losowości.

    Returns:
        Krotka w formacie zwracanym przez run_tabular_batch.
    """
    data, step_cache, device = ctx["data"], ctx["step_cache"], ctx["device"]

    def fit(start: int, end: int):
        return fit_graphsage(
            extract_subgraph(data, start, end, device),
            ctx["arch_name"], ctx["in_channels"], ctx["params"], seed, device,
        )

    thr_y, thr_proba, _ = predict_range_steps(
        fit(1, HP_END_STEP), data, HP_END_STEP + 1, TRAIN_END_STEP, device, step_cache=step_cache
    )
    test_y, test_proba, test_steps = predict_range_steps(
        fit(1, TRAIN_END_STEP), data, TEST_START_STEP, TEST_END_STEP, device, step_cache=step_cache
    )
    return thr_y, thr_proba, test_y, test_proba, test_steps


def run_gnn_retrained(ctx: Dict[str, Any], seed: int) -> RunOutput:
    """
    Przeprowadza przebieg wariantu z ponownym trenowaniem dla GraphSAGE.

    Przed każdym krokiem t sieć uczona jest od początku na podgrafie kroków
    1, ..., t-1 (okno rosnące). Predykcje z kroków 29-34 służą do doboru progu,
    a z kroków 35-49 do oceny.

    Args:
        ctx: kontekst zwrócony przez load_gnn_context.
        seed: ziarno losowości.

    Returns:
        Krotka w formacie zwracanym przez run_tabular_batch.
    """
    common = (ctx["data"], ctx["arch_name"], ctx["in_channels"], ctx["params"])
    kwargs = dict(step_cache=ctx["step_cache"], random_state=seed, verbose=False)
    thr_y, thr_proba, _ = retrain_predict_graph_steps(
        *common, HP_END_STEP + 1, TRAIN_END_STEP, ctx["device"], **kwargs
    )
    test_y, test_proba, test_steps = retrain_predict_graph_steps(
        *common, TEST_START_STEP, TEST_END_STEP, ctx["device"], **kwargs
    )
    return thr_y, thr_proba, test_y, test_proba, test_steps


def run_gnn_incremental(ctx: Dict[str, Any], seed: int) -> MultiRunOutput:
    """
    Przeprowadza jeden przebieg przyrostowego GraphSAGE dla wariantów Online i Frozen.

    Przebieg jest analogiczny do run_tabular_incremental. Ponieważ obliczenia na karcie
    graficznej nie są w pełni deterministyczne, zgodność wariantów dla kroku 35
    sprawdzana jest z większą tolerancją.

    Args:
        ctx: kontekst zwrócony przez load_gnn_context.
        seed: ziarno losowości.

    Returns:
        Słownik z kluczami "Online" i "Frozen"; wartości to krotki w formacie
        zwracanym przez run_tabular_batch.
    """
    data, step_cache, device = ctx["data"], ctx["step_cache"], ctx["device"]
    model = IncrementalGraphSAGE(
        in_channels=ctx["in_channels"], arch_name=ctx["arch_name"], **ctx["params"],
        random_state=seed, device=str(device),
    )
    model.fit_predict_steps(data, 1, HP_END_STEP, step_cache=step_cache)

    frozen_thr_y, frozen_thr_proba, _ = model.predict_steps_frozen(
        data, HP_END_STEP + 1, TRAIN_END_STEP, step_cache=step_cache
    )

    thr_y, thr_proba, _ = model.fit_predict_steps(
        data, HP_END_STEP + 1, TRAIN_END_STEP, step_cache=step_cache
    )

    frozen_test_y, frozen_test_proba, frozen_test_steps = model.predict_steps_frozen(
        data, TEST_START_STEP, TEST_END_STEP, step_cache=step_cache
    )

    test_y, test_proba, test_steps = model.copy().fit_predict_steps(
        data, TEST_START_STEP, TEST_END_STEP, step_cache=step_cache
    )

    assert np.array_equal(frozen_test_y, test_y)
    assert np.array_equal(frozen_test_steps, test_steps)
    check_step35(frozen_test_proba, test_proba, test_steps, "GraphSAGE", atol=1e-5)

    return {
        "Online": (thr_y, thr_proba, test_y, test_proba, test_steps),
        "Frozen": (frozen_thr_y, frozen_thr_proba, frozen_test_y, frozen_test_proba, frozen_test_steps),
    }


def load_gnn_context(payload_path: Path, cache: Dict[str, Any]) -> Dict[str, Any]:
    """
    Wczytuje konfigurację GraphSAGE wybraną podczas strojenia i przygotowuje graf.

    Graf i podgrafy kroków czasowych wczytywane są raz dla każdego typu grafu
    i przechowywane w słowniku cache, dzięki czemu warianty wsadowe i przyrostowe
    korzystają z tych samych danych.

    Args:
        payload_path: ścieżka do pliku .pt zapisanego podczas strojenia GraphSAGE.
        cache: słownik wczytanych grafów, uzupełniany przez funkcję.

    Returns:
        Słownik z kluczami data, step_cache, device, arch_name, graph_type,
        in_channels i params.

    Raises:
        FileNotFoundError: gdy plik payload_path nie istnieje.
    """
    if not payload_path.exists():
        raise FileNotFoundError(f"Brak {payload_path}. Najpierw uruchom główny skrypt GraphSAGE.")
    payload = torch.load(payload_path, weights_only=False, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph_type = payload["graph_type"]
    if graph_type not in cache:
        data = load_processed_data_graphsage(graph_type=graph_type)
        cache[graph_type] = (data, build_step_subgraphs(data, device=device))
    data, step_cache = cache[graph_type]
    return {
        "data": data, "step_cache": step_cache, "device": device,
        "arch_name": payload["arch_name"], "graph_type": graph_type,
        "in_channels": int(payload["in_channels"]), "params": payload["best_params"],
    }


# METRYKI
def pct_in_1std(x: pd.Series) -> float:
    """
    Oblicza odsetek wyników w przedziale średnia ± 1 odchylenie standardowe.

    Args:
        x: wartości jednej miary z kolejnych przebiegów.

    Returns:
        Odsetek w procentach; NaN, gdy wyników jest mniej niż dwa lub odchylenie
        wynosi 0 (wariant deterministyczny).
    """
    x = x.dropna()
    if len(x) < 2 or x.std() == 0:
        return np.nan
    m, s = x.mean(), x.std()
    return 100.0 * float(((x >= m - s) & (x <= m + s)).mean())


def evaluate_run(
    algorithm: str, variant: str, config: str, seed: int, output: RunOutput, run_time_s: float
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Wyznacza próg i oblicza miary jakości dla jednego przebiegu jednego wariantu.

    Próg maksymalizujący F1 wyznaczany jest na predykcjach z kroków 29-34, a następnie
    stosowany bez zmian do kroków testowych. Precyzja, czułość, F1 i PR-AUC liczone są
    dla całego okresu testowego oraz osobno dla kroków 35-42 i 43-49, łącznie dla
    wszystkich transakcji danego okresu.

    Args:
        algorithm: nazwa algorytmu.
        variant: nazwa wariantu (Batch, Retrained, Online lub Frozen).
        config: opis hiperparametrów zapisywany w wynikach.
        seed: ziarno przebiegu.
        output: krotka predykcji w formacie zwracanym przez run_tabular_batch.
        run_time_s: czas przebiegu w sekundach.

    Returns:
        Krotka (słownik z wynikami przebiegu, ramka danych z wynikami krok po kroku).
    """
    thr_y, thr_proba, test_y, test_proba, test_steps = output
    threshold, val_f1 = find_best_threshold(thr_y, thr_proba)

    global_res, per_step = evaluate_batch_stage(
        stage_name=f"{algorithm}_{variant}_seed{seed}",
        threshold=threshold,
        y_true=test_y,
        y_proba=test_proba,
        steps=test_steps,
    )
    row: Dict[str, Any] = {
        "algorithm": algorithm,
        "variant": variant,
        "config": config,
        "seed": seed,
        "threshold": float(threshold),
        "val_f1_29_34": float(val_f1),
        # Czas całego przebiegu run_fn(seed); Online i Frozen powstają w jednym przebiegu,
        # więc mają ten sam czas (łączny dla obu wariantów).
        "run_time_s": float(run_time_s),
    }
    for key in ["pr_auc", "roc_auc", "f1", "precision", "recall", "specificity", "fpr",
                "tn", "fp", "fn", "tp"]:
        row[key] = global_res[key]

    for label, period_mask in [
        (f"{TEST_START_STEP}_{SHIFT_STEP - 1}", test_steps < SHIFT_STEP),
        (f"{SHIFT_STEP}_{TEST_END_STEP}", test_steps >= SHIFT_STEP),
    ]:
        yt = test_y[period_mask]
        yp = (test_proba[period_mask] >= threshold).astype(int)

        row[f"precision_{label}"] = float(precision_score(yt, yp, zero_division=0))
        row[f"recall_{label}"] = float(recall_score(yt, yp, zero_division=0))
        row[f"f1_{label}"] = float(f1_score(yt, yp, zero_division=0))
        row[f"pr_auc_{label}"] = (
            float(average_precision_score(yt, test_proba[period_mask]))
            if 0 < yt.sum() < len(yt)
            else np.nan
        )

    per_step = per_step.drop(columns=["stage"])
    per_step["variant"] = variant
    per_step.insert(0, "seed", seed)
    per_step.insert(0, "algorithm", algorithm)
    return row, per_step


def summarize_and_save(df_runs: pd.DataFrame, df_per_step: pd.DataFrame,
                       seeds_label: str, suffix: str = "") -> None:
    """
    Podsumowuje przebiegi, wypisuje tabele wyników i zapisuje je w plikach CSV.

    Dla każdego algorytmu i wariantu liczona jest średnia, odchylenie standardowe
    i odsetek przebiegów w przedziale średnia ± 1 odchylenie. Pliki zapisywane są
    w katalogu outputs/metrics z końcówką suffix w nazwie.

    Args:
        df_runs: wyniki pojedynczych przebiegów (wiersze zwrócone przez evaluate_run).
        df_per_step: wyniki krok po kroku wszystkich przebiegów.
        seeds_label: opis użytych ziaren wypisywany w nagłówku.
        suffix: końcówka nazw plików wynikowych.
    """
    summary_metrics = [
        "pr_auc", "roc_auc", "f1", "precision", "recall", "threshold",
        f"pr_auc_{TEST_START_STEP}_{SHIFT_STEP - 1}", f"pr_auc_{SHIFT_STEP}_{TEST_END_STEP}",
        f"f1_{TEST_START_STEP}_{SHIFT_STEP - 1}", f"f1_{SHIFT_STEP}_{TEST_END_STEP}",
        "run_time_s",
    ]

    grouped = df_runs.groupby(["algorithm", "variant"], sort=False)[summary_metrics].agg(
        ["mean", "std", pct_in_1std]
    )
    grouped.columns = [f"{m}_{stat}" for m, stat in grouped.columns]
    df_summary = grouped.reset_index()

    df_pretty = df_summary[["algorithm", "variant"]].copy()
    for m in summary_metrics:
        df_pretty[m] = [
            f"{mean:.4f} ± {std:.4f} ({pct:.0f}%)" if pd.notna(pct) else f"{mean:.4f}"
            for mean, std, pct in zip(
                df_summary[f"{m}_mean"], df_summary[f"{m}_std"], df_summary[f"{m}_pct_in_1std"]
            )
        ]

    print("\n" + "=" * 120)
    print(f"PODSUMOWANIE MULTI-SEED (seedy {seeds_label}: ŚREDNIA ± ODCHYLENIE STANDARDOWE "
          "(% PRZEBIEGÓW W ±1 ODCH.))")
    print("=" * 120)
    print(df_pretty.to_string(index=False))

    # Dla każdego algorytmu i każdego wariantu osobno: średnia, odchylenie standardowe
    # i procent przebiegów mieszczących się w przedziale średnia ± 1 odchylenie.
    pct_metrics = ["pr_auc", "f1", "precision", "recall"]
    df_pct = df_summary[["algorithm", "variant"]].copy()
    for m in pct_metrics:
        df_pct[f"{m}_mean"] = df_summary[f"{m}_mean"].round(4)
        df_pct[f"{m}_std"] = df_summary[f"{m}_std"].round(4)
        df_pct[f"{m}_pct_in_1std"] = df_summary[f"{m}_pct_in_1std"].round(0)

    for m in pct_metrics:
        print("\n" + "=" * 90)
        print(f"{m.upper()}: ŚREDNIA, ODCHYLENIE STANDARDOWE I % PRZEBIEGÓW W ±1 ODCH. "
              "(każdy algorytm i wariant osobno)")
        print("=" * 90)
        view = df_pct[["algorithm", "variant", f"{m}_mean", f"{m}_std", f"{m}_pct_in_1std"]].copy()
        view.columns = ["algorytm", "wariant", "średnia", "odchylenie", "% w ±1 odch."]
        view["odchylenie"] = view["odchylenie"].map(lambda v: f"{v:.4f}" if pd.notna(v) else "–")
        view["% w ±1 odch."] = view["% w ±1 odch."].map(
            lambda v: f"{v:.0f}%" if pd.notna(v) else "deterministyczny"
        )
        print(view.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Zakres procentów do opisu w pracy (pomija warianty deterministyczne).
    print()
    for m in ["pr_auc", "f1"]:
        pct = df_summary[f"{m}_pct_in_1std"].dropna()
        if not pct.empty:
            print(f"{m}: w przedziale ±1 odch. std. mieści się od {pct.min():.0f}% "
                  f"do {pct.max():.0f}% przebiegów (zależnie od wariantu)")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    sfx = suffix
    raw_path = METRICS_DIR / f"multiseed_runs{sfx}.csv"
    per_step_path = METRICS_DIR / f"multiseed_per_step{sfx}.csv"
    summary_path = METRICS_DIR / f"multiseed_summary{sfx}.csv"
    pretty_path = METRICS_DIR / f"multiseed_summary_pretty{sfx}.csv"
    pct_path = METRICS_DIR / f"multiseed_pct_in_1std{sfx}.csv"

    df_runs.to_csv(raw_path, index=False)
    df_per_step.to_csv(per_step_path, index=False)
    df_summary.to_csv(summary_path, index=False)
    df_pretty.to_csv(pretty_path, index=False)
    df_pct.to_csv(pct_path, index=False)

    print(f"\nZapisano przebiegi:        {raw_path}")
    print(f"Zapisano krok po kroku:    {per_step_path}")
    print(f"Zapisano podsumowanie:     {summary_path}")
    print(f"Zapisano tabelę mean±std:  {pretty_path}")
    print(f"Zapisano % w ±1 odch.:     {pct_path}")



# MAIN
def parse_args() -> argparse.Namespace:
    """
    Wczytuje argumenty wiersza poleceń.

    Argumenty pozwalają wybrać ziarna (domyślnie 2-21), algorytmy, warianty oraz
    końcówkę nazw plików wynikowych.

    Returns:
        Przestrzeń nazw z polami seeds, suffix, algorithms i variants.
    """
    parser = argparse.ArgumentParser(description="Ewaluacja multi-seed wszystkich modeli.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(2, 22)))
    parser.add_argument(
        "--suffix", default="",
        help="Końcówka nazw plików wynikowych, np. '_gs_online' -> multiseed_runs_gs_online.csv "
             "(żeby przebieg części algorytmów nie nadpisał pełnych wyników).",
    )
    parser.add_argument(
        "--algorithms", nargs="+", default=["lr", "xgb", "graphsage"],
        choices=["lr", "xgb", "graphsage"],
    )
    parser.add_argument(
        "--variants", nargs="+", default=["batch", "retrained", "online", "frozen"],
        choices=["batch", "retrained", "online", "frozen"],
    )
    return parser.parse_args()


def main() -> None:
    """
    Uruchamia ocenę wielu przebiegów dla wybranych algorytmów i wariantów.

    Dla każdego algorytmu wczytywane są hiperparametry zapisane podczas strojenia
    i tworzona jest lista zadań. Każde zadanie uruchamiane jest dla wszystkich ziaren,
    z wyjątkiem wariantów deterministycznych, liczonych tylko raz. Czas przebiegu
    mierzony jest z synchronizacją karty graficznej, a wyniki przekazywane są do
    summarize_and_save.
    """
    args = parse_args()
    print(f"[INFO] Seedy: {args.seeds} | algorytmy: {args.algorithms} | warianty: {args.variants}")

    incremental_variants = [VARIANT_NAMES[v] for v in ("online", "frozen") if v in args.variants]

    jobs: List[Tuple[str, str, List[str], Callable[[int], MultiRunOutput]]] = []

    if "lr" in args.algorithms or "xgb" in args.algorithms:
        X_train, y_train, X_test, y_test = load_processed_data()
        tab = (X_train, y_train, X_test, y_test)

    if "lr" in args.algorithms:
        if "batch" in args.variants or "retrained" in args.variants:
            best_c = joblib.load(MODELS_DIR / "best_lr_batch_model.pkl")["best_c"]
            make_lr = lambda s: create_logistic_regression_pipeline(random_seed=s).set_params(
                model__C=best_c
            )
            if "batch" in args.variants:
                jobs.append(("LogReg", f"C={best_c}", ["Batch"],
                             lambda s: {"Batch": run_tabular_batch(make_lr(s), *tab)}))
            if "retrained" in args.variants:
                jobs.append(("LogReg", f"C={best_c}", ["Retrained"],
                             lambda s: {"Retrained": run_tabular_retrained(make_lr(s), *tab)}))
        if incremental_variants:
            lr_inc_params = joblib.load(MODELS_DIR / "best_lr_incremental_model.pkl")["best_params"]
            jobs.append(("LogReg", str(lr_inc_params), incremental_variants,
                         lambda s: run_tabular_incremental(
                             IncrementalLogReg(**lr_inc_params, random_state=s), *tab,
                             tag="LogReg")))

    if "xgb" in args.algorithms:
        if "batch" in args.variants or "retrained" in args.variants:
            xgb_params = joblib.load(MODELS_DIR / "best_xgb_batch_model.pkl")["best_params"]
            make_xgb = lambda s: create_xgboost_pipeline(
                scale_pos_weight=1.0, random_seed=s
            ).set_params(**xgb_params)
            if "batch" in args.variants:
                jobs.append(("XGBoost", str(xgb_params), ["Batch"],
                             lambda s: {"Batch": run_tabular_batch(make_xgb(s), *tab)}))
            if "retrained" in args.variants:
                jobs.append(("XGBoost", str(xgb_params), ["Retrained"],
                             lambda s: {"Retrained": run_tabular_retrained(make_xgb(s), *tab)}))
        if incremental_variants:
            xgb_inc_params = joblib.load(MODELS_DIR / "best_xgb_incremental_model.pkl")["best_params"]
            jobs.append(("XGBoost", str(xgb_inc_params), incremental_variants,
                         lambda s: run_tabular_incremental(
                             IncrementalXGBoost(**xgb_inc_params, random_state=s), *tab,
                             tag="XGBoost")))

    if "graphsage" in args.algorithms:
        graph_cache: Dict[str, Any] = {}
        if "batch" in args.variants or "retrained" in args.variants:
            gs_batch = load_gnn_context(MODELS_DIR / "best_graphsage_batch_model.pt", graph_cache)
            cfg_batch = f"{gs_batch['arch_name']}_{gs_batch['graph_type']} {gs_batch['params']}"
            if "batch" in args.variants:
                jobs.append(("GraphSAGE", cfg_batch, ["Batch"],
                             lambda s: {"Batch": run_gnn_batch(gs_batch, s)}))
            if "retrained" in args.variants:
                jobs.append(("GraphSAGE", cfg_batch, ["Retrained"],
                             lambda s: {"Retrained": run_gnn_retrained(gs_batch, s)}))
        if incremental_variants:
            gs_inc = load_gnn_context(MODELS_DIR / "best_graphsage_incremental_model.pt", graph_cache)
            cfg_inc = f"{gs_inc['arch_name']}_{gs_inc['graph_type']} {gs_inc['params']}"
            jobs.append(("GraphSAGE", cfg_inc, incremental_variants,
                         lambda s: run_gnn_incremental(gs_inc, s)))

    rows: List[Dict[str, Any]] = []
    per_step_dfs: List[pd.DataFrame] = []

    for algorithm, config, variants, run_fn in jobs:
        deterministic = all((algorithm, v) in DETERMINISTIC_JOBS for v in variants)
        job_seeds = args.seeds[:1] if deterministic else args.seeds
        if deterministic:
            print(f"\n[INFO] {algorithm} {'/'.join(variants)} jest deterministyczny - "
                  f"liczony raz (seed = {job_seeds[0]}).")
        for seed in job_seeds:
            print("\n" + "=" * 75)
            print(f"{algorithm} | {' + '.join(variants)} | seed = {seed}")
            print("=" * 75)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            outputs = run_fn(seed)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            run_time_s = time.perf_counter() - t0
            print(f"Czas przebiegu: {run_time_s:.1f} s")
            for variant in variants:
                row, per_step = evaluate_run(
                    algorithm, variant, config, seed, outputs[variant], run_time_s
                )
                rows.append(row)
                per_step_dfs.append(per_step)

    df_runs = pd.DataFrame(rows)
    df_per_step = pd.concat(per_step_dfs, ignore_index=True)

    summarize_and_save(df_runs, df_per_step, seeds_label=str(args.seeds), suffix=args.suffix)


if __name__ == "__main__":
    main()