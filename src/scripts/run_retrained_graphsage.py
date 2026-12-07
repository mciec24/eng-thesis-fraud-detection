"""
Eksperyment dla GraphSAGE z ponownym trenowaniem przed każdym krokiem.

Skrypt korzysta z konfiguracji i hiperparametrów zapisanych przez skrypt wsadowego
GraphSAGE (outputs/models/best_graphsage_batch_model.pt). Przed każdym krokiem t sieć
uczona jest od początku na podgrafie kroków 1, ..., t-1 (okno rosnące) albo, gdy
ustawiono WINDOW_SIZE, na podgrafie WINDOW_SIZE ostatnich kroków (okno przesuwne).
Próg maksymalizujący F1 wyznaczany jest na predykcjach z kroków 29-34 uzyskanych tą
samą procedurą, a ocena na krokach 35-49 obejmuje próg 0,5 i próg wyznaczony. Wyniki
zapisywane są do plików CSV w katalogu outputs/metrics.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import warnings

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")

from training.graph_utils import (
    build_step_subgraphs, predict_range_steps
)
from models.gnn_models import build_graphsage_model
from data.data_gnn import load_processed_data_graphsage
from evaluation.metrics import evaluate_batch_stage, find_best_threshold, evaluate_predictions
from training.train_graphsage import retrain_predict_graph_steps
from sklearn.metrics import average_precision_score


ROOT_DIR = SRC_DIR.parent

HP_END_STEP = 28
TRAIN_END_STEP = 34
TEST_START_STEP = 35
TEST_END_STEP = 49
DEFAULT_THRESHOLD = 0.5
RANDOM_SEED = 1
WINDOW_SIZE: Optional[int] = None
VARIANT_NAME = "Retrained"


def main() -> None:
    """
    Przeprowadza dobór progu i ocenę wariantu z ponownym trenowaniem dla GraphSAGE.

    Dla okna rosnącego wykonywana jest kontrola spójności: model wytrenowany przed
    krokiem 35 uczy się na tych samych danych (kroki 1-34) co zapisany model wsadowy,
    więc ich predykcje dla kroku 35 powinny być zbliżone. Ze względu na niedeterminizm
    obliczeń na karcie graficznej porównywane jest PR-AUC dla tego kroku, a różnica
    większa niż 0,02 zgłaszana jest jako ostrzeżenie.

    Raises:
        FileNotFoundError: gdy brak pliku z konfiguracją wsadowego GraphSAGE.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Urządzenie obliczeniowe: {device}")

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

    print("\n" + "=" * 75)
    print(f"Batch Retrained GraphSAGE {exp_tag} — predykcje na krokach testowych")
    print("=" * 75)

    test_y, test_proba, test_steps = retrain_predict_graph_steps(
        data, arch_name, in_channels, best_params,
        TEST_START_STEP, TEST_END_STEP, device,
        step_cache=step_cache, window_size=WINDOW_SIZE, random_state=RANDOM_SEED,
    )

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
        ap_ref = average_precision_score(test_y[first_mask], ref_proba)
        ap_ret = average_precision_score(test_y[first_mask], test_proba[first_mask])
        print(
            f"\n[CHECK] Krok {TEST_START_STEP}: max diff prawdopodobieństw = {max_diff:.2e}, "
            f"PR-AUC Batch = {ap_ref:.4f}, PR-AUC Retrained = {ap_ret:.4f}"
        )
        if abs(ap_ref - ap_ret) > 0.02:
            warnings.warn(
                f"Krok {TEST_START_STEP}: PR-AUC Retrained i Batch różni się o "
                f"{abs(ap_ref - ap_ret):.4f} — więcej niż typowy rozrzut GPU.",
                RuntimeWarning,
            )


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


    # PODSUMOWANIE I ZAPIS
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