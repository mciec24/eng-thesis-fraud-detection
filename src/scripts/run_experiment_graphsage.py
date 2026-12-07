"""
Eksperyment dla wsadowej sieci GraphSAGE (wariant wsadowy statyczny).

Dla każdej z czterech konfiguracji (sieć dwuwarstwowa lub trójwarstwowa z połączeniem
rezydualnym, graf skierowany lub nieskierowany) skrypt kolejno:
    1. ocenia model bazowy z ustalonymi z góry hiperparametrami i progiem 0,5,
    2. stroi hiperparametry biblioteką Optuna (czasowa walidacja krzyżowa na krokach
       1-28, kryterium PR-AUC) i ocenia model ze strojonymi hiperparametrami,
       uczony na krokach 1-34, przy progu 0,5,
    3. wyznacza próg maksymalizujący F1 na krokach 29-34 na podstawie modelu
       uczonego na krokach 1-28 i ocenia model finalny z tym progiem.
Do pliku outputs/models/best_graphsage_batch_model.pt zapisywana jest konfiguracja
o najwyższym walidacyjnym PR-AUC, a wyniki wszystkich etapów i prób strojenia -
do plików CSV w katalogu outputs/metrics.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import warnings

import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")
from training.graph_utils import (
    build_step_subgraphs, extract_subgraph, predict_range_steps, set_seed,
)
from models.gnn_models import build_graphsage_model
from data.data_gnn import load_processed_data_graphsage
from evaluation.metrics import evaluate_batch_stage, find_best_threshold
from training.train_graphsage import (
    train_full_batch_graphsage,
    tune_batch_graphsage,
)

ROOT_DIR = SRC_DIR.parent

HP_END_STEP = 28
TRAIN_END_STEP = 34
DEFAULT_THRESHOLD = 0.5
RANDOM_SEED = 1


def main() -> None:
    """
    Przeprowadza strojenie i ocenę wsadowego GraphSAGE dla wszystkich konfiguracji.

    Każda sieć uczona jest pełnowsadowo na podgrafie obejmującym wszystkie kroki zakresu
    uczącego, a predykcje wyznaczane są osobno dla podgrafu każdego kroku. Przed
    utworzeniem każdej sieci ustawiane jest to samo ziarno, dzięki czemu model bazowy,
    model finalny i model do wyznaczania progu startują z powtarzalnych wag
    początkowych. Próg wyznaczany jest na modelu w stanie wcześniejszym (uczonym na
    krokach 1-28) niż model oceniany na zbiorze testowym (uczony na krokach 1-34).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Urządzenie obliczeniowe: {device}")

    n_trials = 30

    all_global_results: List[Dict[str, Any]] = []
    all_per_step_dfs: List[pd.DataFrame] = []
    all_trials_dfs: List[pd.DataFrame] = []

    best_overall_val_pr_auc = -1.0
    best_overall_payload: Optional[Dict[str, Any]] = None

    for graph_type in ["directed", "undirected"]:
        data = load_processed_data_graphsage(graph_type=graph_type)
        step_cache = build_step_subgraphs(data, device=device)
        in_channels = int(data.x.shape[1])

        train_sub_1_28 = extract_subgraph(data, 1, HP_END_STEP, device)
        train_sub_1_34 = extract_subgraph(data, 1, TRAIN_END_STEP, device)

        for arch_name in ["2-Layer-Base", "3-Layer-Residual"]:
            exp_tag = f"{arch_name}_{graph_type}"

            print("\n" + "=" * 75)
            print(
                f"STEP 1: Batch Baseline {exp_tag} "
                f"(hidden=64, epochs=100, lr=1e-3, Threshold={DEFAULT_THRESHOLD})"
            )
            print("=" * 75)

            set_seed(RANDOM_SEED)
            baseline_model = build_graphsage_model(
                arch_name=arch_name,
                in_channels=in_channels,
                hidden_channels=64,
                dropout=0.5,
                aggr="mean",
            ).to(device)

            baseline_model = train_full_batch_graphsage(
                model=baseline_model,
                train_subgraph=train_sub_1_34,
                epochs=100,
                lr=1e-3,
                weight_decay=5e-4,
            )

            test_y, base_test_proba, test_steps = predict_range_steps(
                baseline_model, data, 35, 49, device, step_cache=step_cache
            )
            res_s1, ps_s1 = evaluate_batch_stage(
                stage_name=f"1_Batch_Baseline_{exp_tag}",
                threshold=DEFAULT_THRESHOLD,
                y_true=test_y,
                y_proba=base_test_proba,
                steps=test_steps,
            )
            all_global_results.append(res_s1)
            all_per_step_dfs.append(ps_s1)

            print("\n" + "=" * 75)
            print(
                f"STEP 2: Optuna TPE ({n_trials} prób) dla Batch {exp_tag} "
                f"(4-fold Temporal CV 1-{HP_END_STEP}, PR-AUC)"
            )
            print("=" * 75)

            best_params, trials_df = tune_batch_graphsage(
                data=data,
                in_channels=in_channels,
                arch_name=arch_name,
                device=device,
                step_cache=step_cache,
                n_trials=n_trials,
                random_state=RANDOM_SEED,
            )
            trials_df.insert(0, "graph_type", graph_type)
            trials_df.insert(0, "arch_name", arch_name)
            all_trials_dfs.append(trials_df)

            set_seed(RANDOM_SEED)
            final_model = build_graphsage_model(
                arch_name=arch_name,
                in_channels=in_channels,
                hidden_channels=best_params["hidden_channels"],
                dropout=best_params["dropout"],
                aggr=best_params["aggr"],
            ).to(device)
            final_model = train_full_batch_graphsage(
                model=final_model,
                train_subgraph=train_sub_1_34,
                epochs=best_params["epochs"],
                lr=best_params["lr"],
                weight_decay=best_params["weight_decay"],
            )

            _, tuned_test_proba, _ = predict_range_steps(
                final_model, data, 35, 49, device, step_cache=step_cache
            )
            res_s2, ps_s2 = evaluate_batch_stage(
                stage_name=f"2_Batch_Tuned_{exp_tag}",
                threshold=DEFAULT_THRESHOLD,
                y_true=test_y,
                y_proba=tuned_test_proba,
                steps=test_steps,
            )
            all_global_results.append(res_s2)
            all_per_step_dfs.append(ps_s2)

            print("\n" + "=" * 75)
            print(
                f"STEP 3: Optymalizacja progu decyzyjnego (Batch {exp_tag}, "
                f"Max F1 na Val {HP_END_STEP + 1}-{TRAIN_END_STEP})"
            )
            print("=" * 75)

            set_seed(RANDOM_SEED)
            thresh_model = build_graphsage_model(
                arch_name=arch_name,
                in_channels=in_channels,
                hidden_channels=best_params["hidden_channels"],
                dropout=best_params["dropout"],
                aggr=best_params["aggr"],
            ).to(device)
            
            thresh_model = train_full_batch_graphsage(
                model=thresh_model,
                train_subgraph=train_sub_1_28,
                epochs=best_params["epochs"],
                lr=best_params["lr"],
                weight_decay=best_params["weight_decay"],
            )

            val_thresh_y, val_thresh_proba, _ = predict_range_steps(
                thresh_model, data, HP_END_STEP + 1, TRAIN_END_STEP, device, step_cache=step_cache
            )

            best_threshold, best_val_f1 = find_best_threshold(val_thresh_y, val_thresh_proba)
            print(
                f"Optymalny próg (Batch {exp_tag}, Val {HP_END_STEP + 1}-{TRAIN_END_STEP}): "
                f"{best_threshold:.4f} (Val F1 = {best_val_f1:.4f})"
            )

            res_s3, ps_s3 = evaluate_batch_stage(
                stage_name=f"3_Batch_Final_{exp_tag}",
                threshold=best_threshold,
                y_true=test_y,
                y_proba=tuned_test_proba,
                steps=test_steps,
            )
            all_global_results.append(res_s3)
            all_per_step_dfs.append(ps_s3)

            current_val_pr_auc = float(trials_df.loc[0, "val_pr_auc"])
            if current_val_pr_auc > best_overall_val_pr_auc:
                best_overall_val_pr_auc = current_val_pr_auc
                best_overall_payload = {
                    "arch_name": arch_name,
                    "graph_type": graph_type,
                    "in_channels": in_channels,
                    "model_state_dict": {
                        k: v.detach().cpu() for k, v in final_model.state_dict().items()
                    },
                    "threshold": best_threshold,
                    "best_params": best_params,
                    "val_pr_auc": current_val_pr_auc,
                    "val_f1_at_threshold": best_val_f1,
                }

    # PODSUMOWANIE I ZAPIS DO OSOBNYCH PLIKÓW BATCH
    df_metrics = pd.DataFrame(all_global_results)
    priority_cols = ["step_name", "threshold"]
    cols = priority_cols + [c for c in df_metrics.columns if c not in priority_cols]
    df_metrics = df_metrics[cols]

    df_per_step = pd.concat(all_per_step_dfs, ignore_index=True)
    df_trials = pd.concat(all_trials_dfs, ignore_index=True)

    print("\n=== WYNIKI GLOBALNE — BATCH GRAPHSAGE (KROKI 35-49) ===")
    print(df_metrics.round(4).to_string(index=False))

    output_models_dir = ROOT_DIR / "outputs" / "models"
    output_models_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_models_dir / "best_graphsage_batch_model.pt"

    if best_overall_payload is not None:
        torch.save(best_overall_payload, model_path)
        print(
            f"\nNajlepszy model Batch ogółem (Temporal CV 17-28 Mean PR-AUC = "
            f"{best_overall_val_pr_auc:.4f}): "
            f"{best_overall_payload['arch_name']} ({best_overall_payload['graph_type']})"
        )
        print(f"Zapisano model:         {model_path}")

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    output_metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_metrics_dir / "graphsage_batch_metrics.csv"
    per_step_path = output_metrics_dir / "graphsage_batch_per_step.csv"
    trials_path = output_metrics_dir / "graphsage_batch_optuna_trials.csv"

    df_metrics.to_csv(metrics_path, index=False)
    df_per_step.to_csv(per_step_path, index=False)
    df_trials.to_csv(trials_path, index=False)

    print(f"Zapisano metryki:       {metrics_path}")
    print(f"Zapisano per-step:      {per_step_path}")
    print(f"Zapisano próby Optuny:  {trials_path}")


if __name__ == "__main__":
    main()