"""
Eksperyment dla przyrostowej sieci GraphSAGE (warianty z aktualizacją i zamrożony).

Dla każdej z czterech konfiguracji (sieć dwuwarstwowa lub trójwarstwowa z połączeniem
rezydualnym, graf skierowany lub nieskierowany) skrypt kolejno:
    1. ocenia model bazowy z ustalonymi z góry hiperparametrami i progiem 0,5,
    2. stroi hiperparametry biblioteką Optuna na krokach 17-28 (średnie PR-AUC
       z bloków trzykrokowych) i ocenia model ze strojonymi hiperparametrami
       przy progu 0,5,
    3. wyznacza próg maksymalizujący F1 na krokach 29-34 i ocenia model finalny,
    4. ocenia wariant zamrożony z osobno wyznaczonym progiem.
Do pliku outputs/models/best_graphsage_incremental_model.pt zapisywana jest zawsze
konfiguracja SELECTED_ARCH i SELECTED_GRAPH_TYPE, a wyniki wszystkich etapów
i prób strojenia - do plików CSV w katalogu outputs/metrics.
"""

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
from evaluation.metrics import evaluate_frozen_stage, evaluate_online_stage, find_best_threshold
from training.graph_utils import build_step_subgraphs
from models.incremental_graphsage import IncrementalGraphSAGE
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

# Konfiguracja zapisywana do dalszych eksperymentów (ta sama w paradygmacie wsadowym i przyrostowym).
# Strojenie obejmuje wszystkie 4 konfiguracje (do porównania w pracy), ale do pliku .pt trafia
# zawsze ta wskazana poniżej - zasada prostszego modelu przy braku wyraźnej przewagi bardziej złożonego.
SELECTED_ARCH = "2-Layer-Base"
SELECTED_GRAPH_TYPE = "undirected"


def optimizer_state_to_cpu(optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
    """
    Zwraca kopię stanu optymalizatora z tensorami przeniesionymi na procesor.

    Dzięki temu zapisany plik .pt można wczytać również na komputerze bez karty
    graficznej. Stan oryginalnego optymalizatora nie zmienia się.

    Args:
        optimizer: optymalizator, którego stan jest kopiowany.

    Returns:
        Słownik stanu optymalizatora w formacie zwracanym przez state_dict().
    """
    state_dict = copy.deepcopy(optimizer.state_dict())
    for state in state_dict["state"].values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.detach().cpu()
    return state_dict


def main() -> None:
    """
    Przeprowadza strojenie i ocenę przyrostowego GraphSAGE dla wszystkich konfiguracji.

    Wariant z aktualizacją ocenia się w schemacie test-then-train: model po kroku 34
    kontynuuje uczenie na krokach 35-49 na kopii, dzięki czemu z tego samego stanu
    można wyznaczyć predykcje wariantu zamrożonego. Próg wariantu zamrożonego
    wyznaczany jest na predykcjach modelu w stanie po kroku 28 dla kroków 29-34,
    wykonanych bez aktualizacji. Na koniec wypisywana jest konfiguracja o najwyższym
    walidacyjnym PR-AUC (informacyjnie) i zapisywana konfiguracja wybrana do dalszych
    eksperymentów.

    Raises:
        RuntimeError: gdy wśród badanych konfiguracji nie ma konfiguracji wskazanej
            przez SELECTED_ARCH i SELECTED_GRAPH_TYPE.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Urządzenie obliczeniowe: {device}")

    hp_val_label = f"Val_{HP_START_STEP}_{HP_END_STEP}"
    thresh_val_label = f"Val_{HP_END_STEP + 1}_{TRAIN_END_STEP}"

    all_global_results: List[Dict[str, Any]] = []
    all_per_step_dfs: List[pd.DataFrame] = []
    all_trials_dfs: List[pd.DataFrame] = []

    # Najlepsza konfiguracja na walidacji (tylko informacyjnie) i konfiguracja wybrana do zapisu.
    best_val_pr_auc = -1.0
    best_val_config: Optional[str] = None
    selected_payload: Optional[Dict[str, Any]] = None

    for graph_type in ["directed", "undirected"]:
        data = load_processed_data_graphsage(graph_type=graph_type)
        step_cache = build_step_subgraphs(data, device=device)
        in_channels = int(data.x.shape[1])

        for arch_name in ["2-Layer-Base", "3-Layer-Residual"]:
            exp_tag = f"{arch_name}_{graph_type}"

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

            frozen_val_y, frozen_val_proba, _ = best_model.predict_steps_frozen(
                data, HP_END_STEP + 1, TRAIN_END_STEP, step_cache=step_cache
            )

            thresh_y, thresh_proba, _ = best_model.fit_predict_steps(
                data, HP_END_STEP + 1, TRAIN_END_STEP, step_cache=step_cache
            )

            frozen_test_y, frozen_test_proba, frozen_test_steps = best_model.predict_steps_frozen(
                data, TEST_START_STEP, TEST_END_STEP, step_cache=step_cache
            )
            assert np.array_equal(frozen_test_y, base_online_y)
            assert np.array_equal(frozen_test_steps, base_online_steps)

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

            print("\n=== WYNIKI KROK PO KROKU — INCREMENTAL FROZEN (STEP 4, KROKI 35-49) ===")
            print(frozen_per_step.round(4).to_string(index=False))

            current_val_pr_auc = float(trials_df.loc[0, "val_pr_auc"])
            if current_val_pr_auc > best_val_pr_auc:
                best_val_pr_auc = current_val_pr_auc
                best_val_config = exp_tag

            if arch_name == SELECTED_ARCH and graph_type == SELECTED_GRAPH_TYPE:
                selected_payload = {
                    "arch_name": arch_name,
                    "graph_type": graph_type,
                    "in_channels": in_channels,
                    "model_state_dict": {
                        k: v.detach().cpu() for k, v in best_model.model.state_dict().items()
                    },
                    "optimizer_state_dict": optimizer_state_to_cpu(best_model.optimizer),
                    "threshold": best_threshold,
                    "best_params": best_params,
                    "val_pr_auc": current_val_pr_auc,
                    "val_f1_at_threshold": best_val_f1,
                }

    # PODSUMOWANIE W TERMINALU I ZAPIS PLIKÓW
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

    print(
        f"\nNajlepsza konfiguracja na walidacji (wg {hp_val_label} Mean Block PR-AUC = "
        f"{best_val_pr_auc:.4f}): {best_val_config}"
    )
    if selected_payload is None:
        raise RuntimeError(
            f"Nie znaleziono wybranej konfiguracji {SELECTED_ARCH}_{SELECTED_GRAPH_TYPE} - "
            "sprawdź SELECTED_ARCH i SELECTED_GRAPH_TYPE."
        )
    torch.save(selected_payload, model_path)
    print(
        f"Zapisano konfigurację wybraną do dalszych eksperymentów: "
        f"{selected_payload['arch_name']} ({selected_payload['graph_type']}), "
        f"{hp_val_label} Mean Block PR-AUC = {selected_payload['val_pr_auc']:.4f}"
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