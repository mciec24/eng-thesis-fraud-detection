import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

def prepare_data_graphsage(
    csv_path_classes=ROOT_DIR / "data" / "raw" / "elliptic_txs_classes.csv",
    csv_path_features=ROOT_DIR / "data" / "raw" / "elliptic_txs_features.csv",
    csv_path_edges=ROOT_DIR / "data" / "raw" / "elliptic_txs_edgelist.csv",
    output_dir=ROOT_DIR / "data" / "processed",
):
    print("[INFO] Wczytywanie surowych danych...")
    classes = pd.read_csv(csv_path_classes)
    edges = pd.read_csv(csv_path_edges)

    features_cols = ["txId", "time_stamp"] + [f"features_{i}" for i in range(1, 166)]
    features = pd.read_csv(csv_path_features, header=None, names=features_cols, index_col=False)

    print("[INFO] Mapowanie ID węzłów...")
    mapping = {tx_id: i for i, tx_id in enumerate(features["txId"].values)}

    edges["txId1"] = edges["txId1"].map(mapping)
    edges["txId2"] = edges["txId2"].map(mapping)
    edges = edges.dropna().astype({"txId1": int, "txId2": int})

    x_features = features.drop(columns=["txId", "time_stamp"]).values
    x = torch.tensor(x_features, dtype=torch.float)

    edge_index_directed = torch.tensor(edges[["txId1", "txId2"]].values, dtype=torch.long).t().contiguous()
    
    edge_index_undirected = to_undirected(edge_index_directed)

    df = features[["txId", "time_stamp"]].copy()
    class_col = "type" if "type" in classes.columns else "class"
    class_mapping_dict = classes.set_index("txId")[class_col]

    df["class"] = df["txId"].map(class_mapping_dict)
    df["class"] = df["class"].astype(str).map({"1": 1, "2": 0, "unknown": 2})
    y = torch.tensor(df["class"].values, dtype=torch.long)

    time_stamps = torch.tensor(df["time_stamp"].values, dtype=torch.long)
    is_known = df["class"].values != 2

    train_mask = (df["time_stamp"].values <= 30) & is_known
    val_mask = ((df["time_stamp"].values > 30) & (df["time_stamp"].values <= 34)) & is_known
    test_mask = (df["time_stamp"].values > 34) & is_known

    os.makedirs(output_dir, exist_ok=True)

    for name, edge_idx in [("directed", edge_index_directed), ("undirected", edge_index_undirected)]:
        data = Data(
            x=x,
            edge_index=edge_idx,
            y=y,
            time_stamp=time_stamps,
            train_mask=torch.tensor(train_mask, dtype=torch.bool),
            val_mask=torch.tensor(val_mask, dtype=torch.bool),
            test_mask=torch.tensor(test_mask, dtype=torch.bool),
        )
        
        filepath = os.path.join(output_dir, f"graphsage_data_{name}.pt")
        torch.save(data, filepath)
        print(f"[INFO] Zapisano graf {name.upper()} w: {filepath}")

    print(f"[INFO] Size Train: {data.train_mask.sum().item()} nodes")
    print(f"[INFO] Size Val:   {data.val_mask.sum().item()} nodes")
    print(f"[INFO] Size Test:  {data.test_mask.sum().item()} nodes")


def load_processed_data_graphsage(graph_type="directed", processed_dir=ROOT_DIR / "data" / "processed"):
    data_path = os.path.join(processed_dir, f"graphsage_data_{graph_type}.pt")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Not found: {data_path}.")
    return torch.load(data_path, weights_only=False)

if __name__ == "__main__":
    prepare_data_graphsage()