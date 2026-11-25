import os
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def split_save_data_basemodel(
    csv_path_classes=ROOT_DIR / "data" / "raw" / "elliptic_txs_classes.csv",
    csv_path_features=ROOT_DIR / "data" / "raw" / "elliptic_txs_features.csv",
    output_dir=ROOT_DIR / "data" / "processed",
) -> None:
    classes = pd.read_csv(csv_path_classes)
    classes = classes.rename(columns={"class": "type"})

    features_cols = ["txId", "time_stamp"] + [f"features_{i}" for i in range(1, 166)]
    features = pd.read_csv(
        csv_path_features, header=None, names=features_cols, index_col=False
    )

    df = pd.merge(classes, features, on="txId", how="inner")

    data_base_models = df.loc[df["type"] != "unknown"].copy()
    data_base_models["type"] = data_base_models["type"].astype(str).map({"1": 1, "2": 0})
    if data_base_models["type"].isna().any():
        raise ValueError("Wykryto nieznane wartości etykiet po mapowaniu kolumny 'type'.")
    data_base_models["type"] = data_base_models["type"].astype(int)

    data_base_models = data_base_models.sort_values(
        by=["time_stamp", "txId"], kind="mergesort"
    ).reset_index(drop=True)

    train_data = (
        data_base_models.loc[data_base_models["time_stamp"] <= 34]
        .copy()
        .reset_index(drop=True)
    )
    test_data = (
        data_base_models.loc[data_base_models["time_stamp"] > 34]
        .copy()
        .reset_index(drop=True)
    )

    X_train = train_data.drop(columns=["type"])
    y_train = train_data["type"]

    X_test = test_data.drop(columns=["type"])
    y_test = test_data["type"]

    os.makedirs(output_dir, exist_ok=True)

    X_train.to_parquet(os.path.join(output_dir, "X_train.parquet"), index=False)
    y_train.to_frame().to_parquet(os.path.join(output_dir, "y_train.parquet"), index=False)
    X_test.to_parquet(os.path.join(output_dir, "X_test.parquet"), index=False)
    y_test.to_frame().to_parquet(os.path.join(output_dir, "y_test.parquet"), index=False)


def load_processed_data(processed_dir=ROOT_DIR / "data" / "processed"):
    X_train = pd.read_parquet(os.path.join(processed_dir, "X_train.parquet"))
    y_train = pd.read_parquet(os.path.join(processed_dir, "y_train.parquet"))["type"]
    X_test = pd.read_parquet(os.path.join(processed_dir, "X_test.parquet"))
    y_test = pd.read_parquet(os.path.join(processed_dir, "y_test.parquet"))["type"]

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    split_save_data_basemodel()