import copy
import torch
import torch.nn as nn
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import subgraph

def train_graphsage(
    model,
    data,
    epochs=100,
    lr=0.001,
    weight_decay=5e-4,
    patience=20,
    batch_size=1024,
    device="cpu",
):
    model = model.to(device)

    train_nodes_mask = data.time_stamp <= 30
    train_edge_index, _ = subgraph(
        train_nodes_mask,
        data.edge_index,
        relabel_nodes=False,
        num_nodes=data.num_nodes,
    )
    train_data = copy.copy(data)
    train_data.edge_index = train_edge_index

    train_loader = NeighborLoader(
        train_data,
        num_neighbors=[15, 10],
        batch_size=batch_size,
        input_nodes=data.train_mask,
        shuffle=True,
    )

    val_loaders = []
    val_start_week = 31
    val_end_week = 34

    for current_week in range(val_start_week, val_end_week + 1):
        hist_nodes_mask = data.time_stamp <= current_week
        hist_edge_index, _ = subgraph(
            hist_nodes_mask,
            data.edge_index,
            relabel_nodes=False,
            num_nodes=data.num_nodes,
        )
        
        step_val_data = copy.copy(data)
        step_val_data.edge_index = hist_edge_index
        
        step_val_nodes_mask = (data.time_stamp == current_week) & data.val_mask
        
        if not step_val_nodes_mask.any():
            continue
            
        step_val_loader = NeighborLoader(
            step_val_data,
            num_neighbors=[-1, -1],
            batch_size=batch_size * 2,
            input_nodes=step_val_nodes_mask,
            shuffle=False,
        )
        val_loaders.append(step_val_loader)

    train_labels = data.y[data.train_mask]
    num_class_0 = (train_labels == 0).sum().item()
    num_class_1 = (train_labels == 1).sum().item()
    weight_class_1 = num_class_0 / num_class_1 if num_class_1 > 0 else 1.0

    class_weights = torch.tensor([1.0, weight_class_1], dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_model_wts = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    print(f"Start of GraphSAGE training (Max Epochs: {epochs}, Patience: {patience})...\n")


    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            out = model(batch.x, batch.edge_index)
            target_out = out[: batch.batch_size]
            target_y = batch.y[: batch.batch_size]

            loss = criterion(target_out, target_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_batches += 1

        avg_train_loss = total_loss / total_batches if total_batches > 0 else 0.0

        model.eval()
        tp, fp, fn = 0.0, 0.0, 0.0
        total_val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for step_val_loader in val_loaders:
                for batch in step_val_loader:
                    batch = batch.to(device)
                    out = model(batch.x, batch.edge_index)
                    target_out = out[: batch.batch_size]
                    target_y = batch.y[: batch.batch_size]

                    v_loss = criterion(target_out, target_y)
                    total_val_loss += v_loss.item()
                    val_batches += 1

                    preds = target_out.argmax(dim=1)
                    tp += ((preds == 1) & (target_y == 1)).sum().item()
                    fp += ((preds == 1) & (target_y == 0)).sum().item()
                    fn += ((preds == 0) & (target_y == 1)).sum().item()
                    
                    del batch, out, target_out, target_y

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        val_f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        avg_val_loss = total_val_loss / val_batches if val_batches > 0 else 0.0

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch: {epoch+1:>3} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | Recall: {recall:.4f} | "
                f"Prec: {precision:.4f} | Val F1: {val_f1:.4f}"
            )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"\n[Early Stopping] No improvement in Val F1 for {patience} epochs.")
            break

    model.load_state_dict(best_model_wts)
    return model