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

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))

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

def main():
    set_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Używane urządzenie: {device}")

    all_metrics = []

    for graph_type in ["directed", "undirected"]:
        print("\n" + "=" * 80)
        print(f"Eksperyment: GraphSAGE | Typ grafu: {graph_type.upper()}")
        print("=" * 80)

        data = load_processed_data_graphsage(graph_type=graph_type)
        
        in_channels = data.x.shape[1]
        out_channels = 2

        model = GraphSAGEModel(
            in_channels=in_channels,
            hidden_channels=64,
            out_channels=out_channels,
            dropout=0.5,
        ).to(device)

        trained_model = train_graphsage(
            model=model,
            data=data,
            epochs=100,
            lr=0.001,
            weight_decay=5e-4,
            patience=20,
            batch_size=1024,
            device=device,
        )

        trained_model.eval()
        all_probas = []
        all_trues = []

        
        start_test_week = 35
        end_test_week = int(data.time_stamp.max().item())

        with torch.no_grad():
            for current_week in range(start_test_week, end_test_week + 1):
                
                historical_mask = data.time_stamp <= current_week
                historical_edge_index, _ = subgraph(
                    historical_mask,
                    data.edge_index,
                    relabel_nodes=False,
                    num_nodes=data.num_nodes,
                )
                
                step_data = copy.copy(data)
                step_data.edge_index = historical_edge_index
                
                current_week_test_mask = (data.time_stamp == current_week) & (data.y != 2)
                
                if not current_week_test_mask.any():
                    continue

                test_loader = NeighborLoader(
                    step_data,
                    num_neighbors=[-1, -1],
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

        y_proba = np.array(all_probas)
        y_test = np.array(all_trues)
        y_pred = (y_proba >= 0.5).astype(int)

        results = evaluate_model(
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            model_name=f"Inductive {graph_type.capitalize()} GraphSAGE",
        )

        output_models_dir = ROOT_DIR / "outputs" / "models"
        os.makedirs(output_models_dir, exist_ok=True)
        torch.save(
            {
                "model_state_dict": trained_model.state_dict(),
                "hyperparameters": {"hidden_channels": 64, "batch_size": 1024, "lr": 0.001},
                "threshold": 0.5,
            },
            output_models_dir / f"graphsage_inductive_{graph_type}.pth",
        )

        results["step_name"] = f"GraphSAGE_Inductive_{graph_type.capitalize()}"
        all_metrics.append(results)

    output_metrics_dir = ROOT_DIR / "outputs" / "metrics"
    os.makedirs(output_metrics_dir, exist_ok=True)
    df_metrics = pd.DataFrame(all_metrics)
    cols = ["step_name"] + [col for col in df_metrics.columns if col != "step_name"]
    df_metrics[cols].to_csv(output_metrics_dir / "graphsage_metrics_comparison.csv", index=False)


if __name__ == "__main__":
    main()