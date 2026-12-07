"""
Przygotowanie i wczytywanie danych grafowych zbioru Elliptic dla sieci GraphSAGE.

Moduł buduje z surowych plików CSV obiekty torch_geometric.data.Data w dwóch
wersjach - z grafem skierowanym i nieskierowanym - i zapisuje je w katalogu
data/processed.
"""
import os
from pathlib import Path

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
) -> None:
    """
    Buduje graf transakcji Elliptic i zapisuje go w wersji skierowanej i nieskierowanej.

    Transakcje są sortowane według kroku czasowego i identyfikatora, a identyfikatory
    txId zamieniane na kolejne indeksy wierzchołków. Krawędzie wskazujące na nieznane
    transakcje są usuwane. Etykiety kodowane są jako 1 (nielegalna), 0 (legalna)
    i 2 (nieznana); wierzchołki z etykietą 2 pozostają w grafie i służą do przekazywania
    informacji od sąsiadów. Funkcja sprawdza również, że każda krawędź łączy transakcje
    z tego samego kroku czasowego, co pozwala wycinać podgrafy krok po kroku.

    Args:
        csv_path_classes: ścieżka do pliku z etykietami transakcji.
        csv_path_features: ścieżka do pliku z cechami transakcji (bez nagłówka).
        csv_path_edges: ścieżka do pliku z listą krawędzi.
        output_dir: katalog, w którym zapisywane są pliki
            graphsage_data_directed.pt i graphsage_data_undirected.pt.

    Raises:
        ValueError: gdy występują brakujące lub nieznane etykiety klas albo krawędzie
            łączące transakcje z różnych kroków czasowych.
    """
    print("[INFO] Wczytywanie surowych danych...")
    classes = pd.read_csv(csv_path_classes)
    edges = pd.read_csv(csv_path_edges)

    features_cols = ["txId", "time_stamp"] + [f"features_{i}" for i in range(1, 166)]
    features = pd.read_csv(
        csv_path_features, header=None, names=features_cols, index_col=False
    )

    features = features.sort_values(
        by=["time_stamp", "txId"], kind="mergesort"
    ).reset_index(drop=True)

    print("[INFO] Mapowanie ID węzłów...")
    mapping = {tx_id: i for i, tx_id in enumerate(features["txId"].values)}

    n_edges_raw = len(edges)
    edges["txId1"] = edges["txId1"].map(mapping)
    edges["txId2"] = edges["txId2"].map(mapping)
    edges = edges.dropna().astype({"txId1": int, "txId2": int})
    n_edges_dropped = n_edges_raw - len(edges)
    if n_edges_dropped > 0:
        print(f"[WARN] Usunięto {n_edges_dropped} krawędzi z nieznanymi txId.")

    x_features = features.drop(columns=["txId", "time_stamp"]).values
    x = torch.tensor(x_features, dtype=torch.float)

    edge_index_directed = (
        torch.tensor(edges[["txId1", "txId2"]].values, dtype=torch.long).t().contiguous()
    )
    edge_index_undirected = to_undirected(edge_index_directed)

    df = features[["txId", "time_stamp"]].copy()
    class_col = "type" if "type" in classes.columns else "class"
    class_mapping_dict = classes.set_index("txId")[class_col]

    df["class"] = df["txId"].map(class_mapping_dict)
    df["class"] = df["class"].astype(str).map({"1": 1, "2": 0, "unknown": 2})
    if df["class"].isna().any():
        raise ValueError("Wykryto brakujące lub nieznane etykiety klas w data_gnn.py.")
    y = torch.tensor(df["class"].values, dtype=torch.long)

    time_stamps = torch.tensor(df["time_stamp"].values, dtype=torch.long)

    if not (time_stamps[edge_index_directed[0]] == time_stamps[edge_index_directed[1]]).all():
        raise ValueError(
            "Wykryto krawędzie między różnymi krokami czasowymi! "
            "Ekstrakcja podgrafów per krok wymagałaby dodatkowej obsługi."
        )

    is_known = df["class"].values != 2

    train_mask = (df["time_stamp"].values <= 28) & is_known
    val_mask = ((df["time_stamp"].values > 28) & (df["time_stamp"].values <= 34)) & is_known
    test_mask = (df["time_stamp"].values > 34) & is_known

    os.makedirs(output_dir, exist_ok=True)

    for name, edge_idx in [
        ("directed", edge_index_directed),
        ("undirected", edge_index_undirected),
    ]:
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

    print(f"[INFO] Size Train (1-28):  {data.train_mask.sum().item()} nodes")
    print(f"[INFO] Size Val (29-34):   {data.val_mask.sum().item()} nodes")
    print(f"[INFO] Size Test (35-49):  {data.test_mask.sum().item()} nodes")


def load_processed_data_graphsage(
    graph_type: str = "directed",
    processed_dir=ROOT_DIR / "data" / "processed",
) -> Data:
    """
    Wczytuje graf przygotowany wcześniej przez prepare_data_graphsage.

    Args:
        graph_type: wersja grafu - "directed" (skierowany) lub "undirected" (nieskierowany).
        processed_dir: katalog z zapisanymi plikami grafu.

    Returns:
        Obiekt Data z cechami (x), krawędziami (edge_index), etykietami (y),
        krokami czasowymi (time_stamp) oraz maskami train_mask, val_mask i test_mask.

    Raises:
        FileNotFoundError: gdy plik grafu nie istnieje.
    """
    data_path = os.path.join(processed_dir, f"graphsage_data_{graph_type}.pt")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Not found: {data_path}.")
    return torch.load(data_path, weights_only=False)


if __name__ == "__main__":
    prepare_data_graphsage()