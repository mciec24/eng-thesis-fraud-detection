from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import warnings

import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")

from data.data_gnn import load_processed_data_graphsage
from evaluation.metrics import evaluate_batch_stage, find_best_threshold
from models.incremental_graphsage import build_step_subgraphs, set_seed
from training.train_graphsage import (
    build_graphsage_model,
    extract_range_subgraph,
    predict_range_steps,
    train_full_batch_graphsage,
    tune_batch_graphsage,
)

ROOT_DIR = SRC_DIR.parent

HP_END_STEP = 28
TRAIN_END_STEP = 34
DEFAULT_THRESHOLD = 0.5
RANDOM_SEED = 1


def main() -> None:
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

        # Podgrafy treningowe: 1-28 (pod próg na 29-34) oraz 1-34 (Baseline i finalny refit)
        train_sub_1_28 = extract_range_subgraph(data, 1, HP_END_STEP, device)
        train_sub_1_34 = extract_range_subgraph(data, 1, TRAIN_END_STEP, device)

        for arch_name in ["2-Layer-Base", "3-Layer-Residual"]:
            exp_tag = f"{arch_name}_{graph_type}"

            # =================================================================
            # STEP 1: Batch Baseline (domyślne parametry, trening 1-34, próg = 0.5)
            # =================================================================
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

            # =================================================================
            # STEP 2: Optymalizacja hiperparametrów (Optuna TPE, 4-fold CV na 1-28, PR-AUC)
            # =================================================================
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

            # Refit finalnego modelu na pełnych krokach 1-34 przed ewaluacją na 35-49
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

            # Predykcje na 35-49 liczymy RAZ i wykorzystujemy również w Step 3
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

            # =================================================================
            # STEP 3: Optymalizacja progu decyzyjnego (refit 1-28 -> rozłączne Val 29-34, Max F1)
            # =================================================================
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

    # =========================================================================
    # PODSUMOWANIE I ZAPIS DO OSOBNYCH PLIKÓW BATCH
    # =========================================================================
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