import copy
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

from data.data_gnn import load_processed_data_graphsage
from evaluation.metrics import evaluate_batch_stage, evaluate_predictions, find_best_threshold,evaluate_frozen_stage
from models.incremental_graphsage import IncrementalGraphSAGE, build_step_subgraphs
from training.train_incremental_graphsage import tune_incremental_graphsage

ROOT_DIR = SRC_DIR.parent

HP_START_STEP = 17
HP_END_STEP = 28
HP_BLOCK_SIZE = 3
TRAIN_END_STEP = 34
TEST_START_STEP = 35
TEST_END_STEP = 49
DEFAULT_THRESHOLD = 0.5
RANDOM_SEED = 1
N_TRIALS = 30
VARIANT_NAME = "Online"


def optimizer_state_to_cpu(optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
    """Kopia stanu optymalizatora z tensorami na CPU (plik .pt wczyta się bez CUDA)."""
    state_dict = copy.deepcopy(optimizer.state_dict())
    for state in state_dict["state"].values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.detach().cpu()
    return state_dict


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
    per_step_df["variant"] = VARIANT_NAME
    return [res_val, res_test], per_step_df


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Urządzenie obliczeniowe: {device}")

    hp_val_label = f"Val_{HP_START_STEP}_{HP_END_STEP}"
    thresh_val_label = f"Val_{HP_END_STEP + 1}_{TRAIN_END_STEP}"

    all_global_results: List[Dict[str, Any]] = []
    all_per_step_dfs: List[pd.DataFrame] = []
    all_trials_dfs: List[pd.DataFrame] = []

    best_overall_val_pr_auc = -1.0
    best_overall_payload: Optional[Dict[str, Any]] = None

    for graph_type in ["directed", "undirected"]:
        data = load_processed_data_graphsage(graph_type=graph_type)
        step_cache = build_step_subgraphs(data, device=device)
        in_channels = int(data.x.shape[1])

        for arch_name in ["2-Layer-Base", "3-Layer-Residual"]:
            exp_tag = f"{arch_name}_{graph_type}"

            # =================================================================
            # STEP 1: Baseline (domyślne parametry, próg = 0.5)
            # =================================================================
            print("\n" + "=" * 75)
            print(
                f"STEP 1: Baseline {exp_tag} "
                f"(hidden=64, epochs_per_step=5, init_epochs=5, lr=1e-3, Threshold={DEFAULT_THRESHOLD})"
            )
            print("=" * 75)

            baseline_model = IncrementalGraphSAGE(
                in_channels=in_channels,
                arch_name=arch_name,
                hidden_channels=64,
                dropout=0.5,
                aggr="mean",
                lr=1e-3,
                weight_decay=5e-4,
                epochs_per_step=5,
                init_epochs=5,
                random_state=RANDOM_SEED,
                device=str(device),
            )
            base_val_y, base_val_proba, base_val_steps = baseline_model.fit_predict_steps(
                data, 1, TRAIN_END_STEP, step_cache=step_cache
            )
            base_hp_mask = (base_val_steps >= HP_START_STEP) & (base_val_steps <= HP_END_STEP)

            # Kontynuacja test-then-train na krokach testowych (model po kroku 34)
            base_online_y, base_online_proba, base_online_steps = baseline_model.fit_predict_steps(
                data, TEST_START_STEP, TEST_END_STEP, step_cache=step_cache
            )

            step1_global, step1_per_step = evaluate_online_stage(
                stage_prefix=f"1_Baseline_{exp_tag}",
                threshold=DEFAULT_THRESHOLD,
                val_y=base_val_y[base_hp_mask],
                val_proba=base_val_proba[base_hp_mask],
                val_label=hp_val_label,
                test_y=base_online_y,
                test_proba=base_online_proba,
                test_steps=base_online_steps,
            )
            all_global_results.extend(step1_global)
            all_per_step_dfs.append(step1_per_step)

            # =================================================================
            # STEP 2: Optymalizacja hiperparametrów (Optuna TPE, Val 17-28, Mean Block PR-AUC)
            # =================================================================
            print("\n" + "=" * 75)
            print(
                f"STEP 2: Optuna TPE ({N_TRIALS} prób) dla {exp_tag} na {hp_val_label} "
                f"(Mean PR-AUC po blokach {HP_BLOCK_SIZE}-krokowych)"
            )
            print("=" * 75)

            best_model, best_params, best_val_y, best_val_proba, trials_df = (
                tune_incremental_graphsage(
                    data=data,
                    in_channels=in_channels,
                    arch_name=arch_name,
                    step_cache=step_cache,
                    n_trials=N_TRIALS,
                    random_state=RANDOM_SEED,
                    device=str(device),
                    hp_start_step=HP_START_STEP,
                    hp_end_step=HP_END_STEP,
                    block_size=HP_BLOCK_SIZE,
                )
            )
            trials_df.insert(0, "graph_type", graph_type)
            trials_df.insert(0, "arch_name", arch_name)
            all_trials_dfs.append(trials_df)

            # FROZEN (pod próg): stan po kroku 28 -> predykcje 29-34 BEZ aktualizacji
            frozen_val_y, frozen_val_proba, _ = best_model.predict_steps_frozen(
                data, HP_END_STEP + 1, TRAIN_END_STEP, step_cache=step_cache
            )

            # Kontynuacja test-then-train zwycięskiego modelu (stan po kroku 28) na oknie 29-34 -> pod próg
            thresh_y, thresh_proba, _ = best_model.fit_predict_steps(
                data, HP_END_STEP + 1, TRAIN_END_STEP, step_cache=step_cache
            )
                        # FROZEN (test): stan po kroku 34 -> predykcje 35-49 BEZ aktualizacji
            frozen_test_y, frozen_test_proba, frozen_test_steps = best_model.predict_steps_frozen(
                data, TEST_START_STEP, TEST_END_STEP, step_cache=step_cache
            )
            assert np.array_equal(frozen_test_y, base_online_y)
            assert np.array_equal(frozen_test_steps, base_online_steps)

            # Test Online: kopia modelu po kroku 34 kontynuuje test-then-train na 35-49
            tuned_online_y, tuned_online_proba, tuned_online_steps = (
                best_model.copy().fit_predict_steps(
                    data, TEST_START_STEP, TEST_END_STEP, step_cache=step_cache
                )
            )

            assert np.array_equal(base_online_steps, tuned_online_steps)
            assert np.array_equal(base_online_y, tuned_online_y)

            step2_global, step2_per_step = evaluate_online_stage(
                stage_prefix=f"2_Tuned_{exp_tag}",
                threshold=DEFAULT_THRESHOLD,
                val_y=best_val_y,
                val_proba=best_val_proba,
                val_label=hp_val_label,
                test_y=tuned_online_y,
                test_proba=tuned_online_proba,
                test_steps=tuned_online_steps,
            )
            all_global_results.extend(step2_global)
            all_per_step_dfs.append(step2_per_step)

            # =================================================================
            # STEP 3: Optymalizacja progu decyzyjnego (Max F1 na 29-34, test-then-train)
            # =================================================================
            print("\n" + "=" * 75)
            print(
                f"STEP 3: Optymalizacja progu decyzyjnego ({exp_tag}, "
                f"Max F1 na {thresh_val_label})"
            )
            print("=" * 75)

            best_threshold, best_val_f1 = find_best_threshold(thresh_y, thresh_proba)
            print(
                f"Optymalny próg Online ({exp_tag}, {thresh_val_label}): "
                f"{best_threshold:.4f} (Val F1 = {best_val_f1:.4f})"
            )

            step3_global, step3_per_step = evaluate_online_stage(
                stage_prefix=f"3_Final_{exp_tag}",
                threshold=best_threshold,
                val_y=thresh_y,
                val_proba=thresh_proba,
                val_label=thresh_val_label,
                test_y=tuned_online_y,
                test_proba=tuned_online_proba,
                test_steps=tuned_online_steps,
            )
            all_global_results.extend(step3_global)
            all_per_step_dfs.append(step3_per_step)

                        # =================================================================
            # STEP 4: Incremental Frozen
            # =================================================================
            frozen_global, frozen_per_step, frozen_threshold, frozen_val_f1 = evaluate_frozen_stage(
                stage_prefix=f"4_Frozen_{exp_tag}",
                val_y=frozen_val_y,
                val_proba=frozen_val_proba,
                val_label=thresh_val_label,
                test_y=frozen_test_y,
                test_proba=frozen_test_proba,
                test_steps=frozen_test_steps,
                default_threshold=DEFAULT_THRESHOLD,
            )
            print(f"[{exp_tag}] Próg Frozen: {frozen_threshold:.4f} (Val F1 = {frozen_val_f1:.4f})")
            all_global_results.extend(frozen_global)
            all_per_step_dfs.append(frozen_per_step)

            print(f"\n=== WYNIKI KROK PO KROKU — FINALNY MODEL ONLINE ({exp_tag}, KROKI 35-49) ===")
            print(step3_per_step.round(4).to_string(index=False))

            # Wybór najlepszej konfiguracji (architektura + typ grafu) WYŁĄCZNIE po Val 17-28
            current_val_pr_auc = float(trials_df.loc[0, "val_pr_auc"])
            if current_val_pr_auc > best_overall_val_pr_auc:
                best_overall_val_pr_auc = current_val_pr_auc
                best_overall_payload = {
                    "arch_name": arch_name,
                    "graph_type": graph_type,
                    "in_channels": in_channels,
                    # stan po kroku 34 (punkt startowy dla testu Online, bez danych testowych)
                    "model_state_dict": {
                        k: v.detach().cpu() for k, v in best_model.model.state_dict().items()
                    },
                    "optimizer_state_dict": optimizer_state_to_cpu(best_model.optimizer),
                    "threshold": best_threshold,
                    "best_params": best_params,
                    "val_pr_auc": current_val_pr_auc,
                    "val_f1_at_threshold": best_val_f1,
                }

    # =========================================================================
    # PODSUMOWANIE W TERMINALU I ZAPIS PLIKÓW
    # =========================================================================
    df_metrics = pd.DataFrame(all_global_results)
    priority_cols = ["step_name", "threshold"]
    cols = priority_cols + [c for c in df_metrics.columns if c not in priority_cols]
    df_metrics = df_metrics[cols]

    df_per_step = pd.concat(all_per_step_dfs, ignore_index=True)
    df_trials = pd.concat(all_trials_dfs, ignore_index=True)

    print("\n=== WYNIKI GLOBALNE (WSZYSTKIE ETAPY I KONFIGURACJE) ===")
    print(df_metrics.round(4).to_string(index=False))

    output_models_dir = ROOT_DIR / "outputs" / "models"
    output_models_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_models_dir / "best_graphsage_incremental_model.pt"

    if best_overall_payload is not None:
        torch.save(best_overall_payload, model_path)
        print(
            f"\nNajlepszy model ogółem (wg {hp_val_label} Mean Block PR-AUC = "
            f"{best_overall_val_pr_auc:.4f}): "
            f"{best_overall_payload['arch_name']} ({best_overall_payload['graph_type']})"
        )
        print(f"Zapisano model:         {model_path}")

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    output_metrics_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_metrics_dir / "graphsage_incremental_metrics.csv"
    per_step_path = output_metrics_dir / "graphsage_incremental_per_step.csv"
    trials_path = output_metrics_dir / "graphsage_incremental_optuna_trials.csv"

    df_metrics.to_csv(metrics_path, index=False)
    df_per_step.to_csv(per_step_path, index=False)
    df_trials.to_csv(trials_path, index=False)

    print(f"Zapisano metryki:       {metrics_path}")
    print(f"Zapisano per-step:      {per_step_path}")
    print(f"Zapisano próby Optuny:  {trials_path}")


if __name__ == "__main__":
    main()