import os
import random
import sys
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import subgraph
import optuna
from sklearn.metrics import precision_recall_curve

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.serialization")

from data.data_gnn import load_processed_data_graphsage
from evaluation.metrics import evaluate_model
from models.gnn_models import GraphSAGEModel
from training.train_graphsage import train_graphsage

ROOT_DIR = SRC_DIR.parent

def set_seed(seed: int = 1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_inductive_test_predictions(trained_model, data, device, start_test_week=35):
    trained_model.eval()
    all_probas = []
    all_trues = []
    end_test_week = int(data.time_stamp.max().item())

    with torch.no_grad():
        for current_week in range(start_test_week, end_test_week + 1):
            historical_mask = data.time_stamp <= current_week
            historical_edge_index, _ = subgraph(
                historical_mask, data.edge_index, relabel_nodes=False, num_nodes=data.num_nodes,
            )
            step_data = copy.copy(data)
            step_data.edge_index = historical_edge_index

            current_week_test_mask = (data.time_stamp == current_week) & (data.y != 2)
            if not current_week_test_mask.any():
                continue

            test_loader = NeighborLoader(
                step_data, 
                num_neighbors=[100, 100],
                batch_size=2048,
                input_nodes=current_week_test_mask, 
                shuffle=False,
            )

            for batch in test_loader:
                batch = batch.to(device)
                out = trained_model(batch.x, batch.edge_index)
                target_out = out[: batch.batch_size]
                probs = F.softmax(target_out, dim=1)[:, 1].cpu().numpy()
                trues = batch.y[: batch.batch_size].cpu().numpy()
                all_probas.extend(probs)
                all_trues.extend(trues)
                del batch, out, target_out

    return np.array(all_trues), np.array(all_probas)


def get_inductive_val_predictions(trained_model, data, device):
    trained_model.eval()
    all_probas = []
    all_trues = []

    with torch.no_grad():
        for current_week in range(31, 35):
            historical_mask = data.time_stamp <= current_week
            historical_edge_index, _ = subgraph(
                historical_mask, data.edge_index, relabel_nodes=False, num_nodes=data.num_nodes,
            )
            step_data = copy.copy(data)
            step_data.edge_index = historical_edge_index
            current_week_test_mask = (data.time_stamp == current_week) & (data.y != 2)
            if not current_week_test_mask.any():
                continue
            test_loader = NeighborLoader(
                step_data, num_neighbors=[100, 100], batch_size=2048,
                input_nodes=current_week_test_mask, shuffle=False,
            )
            for batch in test_loader:
                batch = batch.to(device)
                out = trained_model(batch.x, batch.edge_index)
                target_out = out[: batch.batch_size]
                probs = F.softmax(target_out, dim=1)[:, 1].cpu().numpy()
                trues = batch.y[: batch.batch_size].cpu().numpy()
                all_probas.extend(probs)
                all_trues.extend(trues)
                del batch, out, target_out
    return np.array(all_trues), np.array(all_probas)

def find_optimal_threshold(y_true, y_proba):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = np.divide(
        2 * (precisions * recalls),
        (precisions + recalls),
        out=np.zeros_like(precisions),
        where=(precisions + recalls) != 0
    )
    optimal_idx = np.argmax(f1_scores)
    if optimal_idx == len(thresholds):
        return thresholds[-1]
    return thresholds[optimal_idx]


def objective(trial, data, in_channels, out_channels, device):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    set_seed(1)

    hidden_channels = trial.suggest_categorical("hidden_channels", [32, 64, 128])
    aggr = trial.suggest_categorical("aggr", ["mean", "add"])
    dropout = trial.suggest_float("dropout", 0.3, 0.6, step=0.1)
    n1 = trial.suggest_categorical("n1", [10, 15, 25])
    n2 = trial.suggest_categorical("n2", [5, 10, 15])
    
    model = GraphSAGEModel(in_channels, hidden_channels, out_channels, dropout=dropout, aggr=aggr).to(device)
    
    _, val_f1 = train_graphsage(
        model=model, data=data, epochs=60, lr=0.001, patience=10, 
        device=device, use_scheduler=True, train_num_neighbors=[n1, n2]
    )
    return val_f1

def main():
    set_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_metrics = []

    for graph_type in ["directed", "undirected"]:
        print("\n" + "#"*80)
        print(f"Experiments for: {graph_type.upper()} graph.")
        print("#"*80)
        
        data = load_processed_data_graphsage(graph_type=graph_type)
        in_channels = data.x.shape[1]
        out_channels = 2

        print("\n" + "="*80)
        print(f"STEP 1: Baseline GraphSAGE ({graph_type.upper()})")
        print("="*80)
        set_seed(1)
        model_baseline = GraphSAGEModel(in_channels, 64, out_channels, dropout=0.5).to(device)
        trained_model_baseline, _ = train_graphsage(
            model=model_baseline, data=data, epochs=100, lr=0.001, patience=20, device=device, use_scheduler=False
        )
        y_test_s1, y_proba_s1 = get_inductive_test_predictions(trained_model_baseline, data, device)
        res_step1 = evaluate_model(y_test_s1, (y_proba_s1 >= 0.5).astype(int), y_proba_s1, f"1_Baseline_Constant_LR_{graph_type.capitalize()}")
        res_step1["step_name"] = f"1_Baseline_{graph_type.capitalize()}"
        all_metrics.append(res_step1)

        print("\n" + "="*80)
        print(f"STEP 2:  ({graph_type.upper()}) LR Scheduler")
        print("="*80)
        set_seed(1) 
        model_scheduler = GraphSAGEModel(in_channels, 64, out_channels, dropout=0.5).to(device)
        trained_model_scheduler, _ = train_graphsage(
            model=model_scheduler, data=data, epochs=100, lr=0.001, patience=20, device=device, use_scheduler=True
        )
        y_test_s2, y_proba_s2 = get_inductive_test_predictions(trained_model_scheduler, data, device)
        res_step2 = evaluate_model(y_test_s2, (y_proba_s2 >= 0.5).astype(int), y_proba_s2, f"2_Optimized_LRScheduler_{graph_type.capitalize()}")
        res_step2["step_name"] = f"2_LRScheduler_{graph_type.capitalize()}"
        all_metrics.append(res_step2)


        print("\n" + "="*80)
        print(f"STEP 3: optimize parameters ({graph_type.upper()})")
        print("="*80)
        
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=1)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        study.optimize(lambda trial: objective(trial, data, in_channels, out_channels, device), n_trials=10, show_progress_bar=True)
        
        best_p = study.best_params
        print(f"\n Best found parameters: {best_p}")
        
        print("\nTraining model with new parameters.")
        set_seed(1)
        model_optuna = GraphSAGEModel(
            in_channels, hidden_channels=best_p["hidden_channels"], 
            out_channels=out_channels, dropout=best_p["dropout"], aggr=best_p["aggr"]
        ).to(device)
        
        trained_model_optuna, _ = train_graphsage(
            model=model_optuna, data=data, epochs=100, lr=0.001, patience=20, 
            device=device, use_scheduler=True, train_num_neighbors=[best_p["n1"], best_p["n2"]]
        )
        
        y_test_s3, y_proba_s3 = get_inductive_test_predictions(trained_model_optuna, data, device)
        res_step3 = evaluate_model(y_test_s3, (y_proba_s3 >= 0.5).astype(int), y_proba_s3, f"3_Optuna_Structure_{graph_type.capitalize()}")
        res_step3["step_name"] = f"3_Structure_{graph_type.capitalize()}"
        all_metrics.append(res_step3)
        

        print("\n" + "="*80)
        print(f"STEP 4: Focal Loss ({graph_type.upper()})")
        print("="*80)
        set_seed(1)
        model_focal = GraphSAGEModel(
            in_channels, hidden_channels=best_p["hidden_channels"], 
            out_channels=out_channels, dropout=best_p["dropout"], aggr=best_p["aggr"]
        ).to(device)
        
        trained_model_focal, _ = train_graphsage(
            model=model_focal, data=data, epochs=100, lr=0.001, patience=20, 
            device=device, use_scheduler=True, train_num_neighbors=[best_p["n1"], best_p["n2"]],
            use_focal_loss=True
        )
        
        y_test_s4, y_proba_s4 = get_inductive_test_predictions(trained_model_focal, data, device)
        res_step4 = evaluate_model(y_test_s4, (y_proba_s4 >= 0.5).astype(int), y_proba_s4, f"4_FocalLoss_{graph_type.capitalize()}")
        res_step4["step_name"] = f"4_FocalLoss_{graph_type.capitalize()}"
        all_metrics.append(res_step4)


        print("\n" + "="*80)
        print(f"STEP 5: Optimizing Threshold with validating data ({graph_type.upper()})")
        print("="*80)

        y_val_true, y_val_proba = get_inductive_val_predictions(trained_model_focal, data, device)

        optimal_threshold = find_optimal_threshold(y_val_true, y_val_proba)
        print(f"\nBest threshold: {optimal_threshold:.4f}")
        
        y_pred_s5 = (y_proba_s4 >= optimal_threshold).astype(int)
        res_step5 = evaluate_model(y_test_s4, y_pred_s5, y_proba_s4, f"5_Optimized_Threshold_{graph_type.capitalize()}")
        res_step5["step_name"] = f"5_Threshold_{graph_type.capitalize()}"
        all_metrics.append(res_step5)


    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    os.makedirs(output_metrics_dir, exist_ok=True)
    df_metrics = pd.DataFrame(all_metrics)
    cols = ["step_name"] + [col for col in df_metrics.columns if col != "step_name"]
    df_metrics[cols].to_csv(output_metrics_dir / "graphsage_incremental_metrics.csv", index=False)

if __name__ == "__main__":
    main()