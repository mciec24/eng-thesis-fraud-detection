from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")

from data.data_gnn import load_processed_data_graphsage
from evaluation.metrics import evaluate_batch_stage, evaluate_predictions, find_best_threshold
from models.incremental_graphsage import StepCache, build_step_subgraphs, set_seed
from training.train_graphsage import (
    build_graphsage_model,
    extract_range_subgraph,
    predict_range_steps,
    train_full_batch_graphsage,
)

ROOT_DIR = SRC_DIR.parent

HP_END_STEP = 28
TRAIN_END_STEP = 34
TEST_START_STEP = 35
TEST_END_STEP = 49
DEFAULT_THRESHOLD = 0.5
RANDOM_SEED = 1
WINDOW_SIZE: Optional[int] = None  # None = okno rosnące; np. 10 = okno przesuwne z 10 ostatnich kroków
VARIANT_NAME = "Retrained"


def retrain_predict_graph_steps(
    data: Data,
    arch_name: str,
    in_channels: int,
    params: Dict[str, Any],
    stream_start: int,
    stream_end: int,
    device: torch.device,
    step_cache: Optional[StepCache] = None,
    window_size: Optional[int] = None,
    random_state: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Wsadowy GraphSAGE z ponownym trenowaniem po każdym kroku (batch retraining).
    Dla każdego kroku t z [stream_start, stream_end]:
      1. nowy model (ten sam seed i hiperparametry co model wsadowy) trenowany OD ZERA
         na podgrafie kroków 1..t-1 (albo t-window_size..t-1 przy oknie przesuwnym),
      2. predykcja dla kroku t (bez aktualizacji wag).
    Etykiety kroku t trafiają do danych uczących dopiero przy kroku t+1.
    """
    y_true: List[int] = []
    y_proba: List[float] = []
    eval_steps: List[int] = []

    for current_step in range(stream_start, stream_end + 1):
        fit_start = 1 if window_size is None else max(1, current_step - window_size)
        fit_end = current_step - 1
        train_sub = extract_range_subgraph(data, fit_start, fit_end, device)

        set_seed(random_state)
        model = build_graphsage_model(
            arch_name=arch_name,
            in_channels=in_channels,
            hidden_channels=params["hidden_channels"],
            dropout=params["dropout"],
            aggr=params["aggr"],
        ).to(device)
        model = train_full_batch_graphsage(
            model=model,
            train_subgraph=train_sub,
            epochs=params["epochs"],
            lr=params["lr"],
            weight_decay=params["weight_decay"],
        )

        step_y, step_proba, step_ids = predict_range_steps(
            model, data, current_step, current_step, device, step_cache=step_cache
        )
        y_true.extend(step_y.tolist())
        y_proba.extend(step_proba.tolist())
        eval_steps.extend(step_ids.tolist())

        print(
            f"[Retrain] krok {current_step}: fit na krokach {fit_start}-{fit_end} "
            f"(etykietowane n={int(train_sub[4].sum().item())}), predykcja n={len(step_y)}"
        )

        del model, train_sub
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return np.array(y_true), np.array(y_proba), np.array(eval_steps)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Urządzenie obliczeniowe: {device}")

    # Konfiguracja (architektura, typ grafu, hiperparametry) wybrana w skrypcie wsadowym
    # WYŁĄCZNIE na podstawie walidacji 17-28 — dokładnie ta sama co w wariancie Batch.
    batch_payload_path = ROOT_DIR / "outputs" / "models" / "best_graphsage_batch_model.pt"
    if not batch_payload_path.exists():
        raise FileNotFoundError(
            f"Brak {batch_payload_path}. Najpierw uruchom skrypt wsadowego GraphSAGE."
        )
    payload = torch.load(batch_payload_path, weights_only=False, map_location="cpu")
    arch_name = payload["arch_name"]
    graph_type = payload["graph_type"]
    in_channels = int(payload["in_channels"])
    best_params = payload["best_params"]

    data = load_processed_data_graphsage(graph_type=graph_type)
    step_cache = build_step_subgraphs(data, device=device)
    exp_tag = f"{arch_name}_{graph_type}"
    thresh_val_label = f"Val_{HP_END_STEP + 1}_{TRAIN_END_STEP}"
    window_label = "expanding" if WINDOW_SIZE is None else f"sliding_{WINDOW_SIZE}"

    all_global_results: List[Dict[str, Any]] = []
    all_per_step_dfs: List[pd.DataFrame] = []

    # =========================================================================
    # PRÓG: retraining na oknie 29-34 (fit na 1..t-1 -> predykcja t)
    # =========================================================================
    print("\n" + "=" * 75)
    print(
        f"Batch Retrained GraphSAGE {exp_tag} (okno={window_label}) — "
        f"dobór progu na {thresh_val_label}"
    )
    print(f"Parametry: {best_params}")
    print("=" * 75)

    val_y, val_proba, _ = retrain_predict_graph_steps(
        data, arch_name, in_channels, best_params,
        HP_END_STEP + 1, TRAIN_END_STEP, device,
        step_cache=step_cache, window_size=WINDOW_SIZE, random_state=RANDOM_SEED,
    )
    optimal_threshold, best_val_f1 = find_best_threshold(val_y, val_proba)
    print(
        f"Optymalny próg Retrained ({thresh_val_label}): "
        f"{optimal_threshold:.4f} (Val F1 = {best_val_f1:.4f})"
    )

    res_val = evaluate_predictions(
        val_y, val_proba, optimal_threshold,
        f"3_Batch_{VARIANT_NAME}_{exp_tag}_{thresh_val_label}",
    )
    res_val["threshold"] = float(optimal_threshold)
    all_global_results.append(res_val)

    # =========================================================================
    # TEST: retraining na krokach 35-49 (fit na 1..t-1 -> predykcja t)
    # =========================================================================
    print("\n" + "=" * 75)
    print(f"Batch Retrained GraphSAGE {exp_tag} — predykcje na krokach testowych")
    print("=" * 75)

    test_y, test_proba, test_steps = retrain_predict_graph_steps(
        data, arch_name, in_channels, best_params,
        TEST_START_STEP, TEST_END_STEP, device,
        step_cache=step_cache, window_size=WINDOW_SIZE, random_state=RANDOM_SEED,
    )

    # Kontrola spójności: krok 35 przewiduje model trenowany na 1-34 tym samym seedem,
    # czyli powinien dać (prawie) te same prawdopodobieństwa co zapisany model Batch.
    if WINDOW_SIZE is None:
        ref_model = build_graphsage_model(
            arch_name=arch_name,
            in_channels=in_channels,
            hidden_channels=best_params["hidden_channels"],
            dropout=best_params["dropout"],
            aggr=best_params["aggr"],
        ).to(device)
        ref_model.load_state_dict(payload["model_state_dict"])
        _, ref_proba, _ = predict_range_steps(
            ref_model, data, TEST_START_STEP, TEST_START_STEP, device, step_cache=step_cache
        )
        first_mask = test_steps == TEST_START_STEP
        max_diff = float(np.max(np.abs(ref_proba - test_proba[first_mask])))
        if max_diff > 1e-4:
            warnings.warn(
                f"Krok {TEST_START_STEP}: Retrained różni się od modelu Batch (1-34) "
                f"o max {max_diff:.2e}. Na GPU niewielkie różnice wynikają z "
                "niedeterministycznych operacji agregacji; duże różnice oznaczają niezgodność "
                "danych lub hiperparametrów.",
                RuntimeWarning,
            )
        else:
            print(f"\n[OK] Krok {TEST_START_STEP}: Retrained == Batch (1-34), max diff = {max_diff:.2e}.")

    for stage_name, threshold in [
        (f"2_Batch_{VARIANT_NAME}_Tuned_{exp_tag}", DEFAULT_THRESHOLD),
        (f"3_Batch_{VARIANT_NAME}_Final_{exp_tag}", optimal_threshold),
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
    df_metrics["arch_name"] = arch_name
    df_metrics["graph_type"] = graph_type
    df_metrics["window"] = window_label
    priority_cols = ["step_name", "threshold"]
    cols = priority_cols + [c for c in df_metrics.columns if c not in priority_cols]
    df_metrics = df_metrics[cols]

    df_per_step = pd.concat(all_per_step_dfs, ignore_index=True)

    print("\n=== WYNIKI GLOBALNE — BATCH RETRAINED GRAPHSAGE ===")
    print(df_metrics.round(4).to_string(index=False))

    print("\n=== WYNIKI KROK PO KROKU — BATCH RETRAINED (FINAL, KROKI 35-49) ===")
    print(all_per_step_dfs[-1].round(4).to_string(index=False))

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    output_metrics_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if WINDOW_SIZE is None else f"_w{WINDOW_SIZE}"
    metrics_path = output_metrics_dir / f"graphsage_batch_retrained{suffix}_metrics.csv"
    per_step_path = output_metrics_dir / f"graphsage_batch_retrained{suffix}_per_step.csv"

    df_metrics.to_csv(metrics_path, index=False)
    df_per_step.to_csv(per_step_path, index=False)

    print(f"\nZapisano metryki:  {metrics_path}")
    print(f"Zapisano per-step: {per_step_path}")


if __name__ == "__main__":
    main()