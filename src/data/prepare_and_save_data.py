"""
Przygotowanie i wczytywanie danych tablicowych zbioru Elliptic dla regresji logistycznej
i XGBoosta.

Moduł łączy cechy transakcji z etykietami, pozostawia wyłącznie transakcje o znanej
etykiecie, dzieli dane chronologicznie na część uczącą i testową i zapisuje je
w plikach Parquet w katalogu data/processed.
"""

import os
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def split_save_data_basemodel(
    csv_path_classes=ROOT_DIR / "data" / "raw" / "elliptic_txs_classes.csv",
    csv_path_features=ROOT_DIR / "data" / "raw" / "elliptic_txs_features.csv",
    output_dir=ROOT_DIR / "data" / "processed",
) -> None:
    """
    Tworzy chronologiczny podział danych tablicowych i zapisuje go na dysku.

    Cechy transakcji są łączone z etykietami według identyfikatora txId, a transakcje
    o nieznanej etykiecie są usuwane. Etykiety kodowane są jako 1 (nielegalna)
    i 0 (legalna). Dane są sortowane według kroku czasowego i identyfikatora, a następnie
    dzielone na część uczącą (kroki 1-34) i testową (kroki 35-49). Kolumny txId
    i time_stamp pozostają w macierzach cech - time_stamp jest potrzebny do podziałów
    czasowych i uczenia krok po kroku, a obie kolumny są usuwane dopiero wewnątrz modeli.

    Args:
        csv_path_classes: ścieżka do pliku z etykietami transakcji.
        csv_path_features: ścieżka do pliku z cechami transakcji (bez nagłówka).
        output_dir: katalog, w którym zapisywane są pliki X_train.parquet,
            y_train.parquet, X_test.parquet i y_test.parquet.

    Raises:
        ValueError: gdy po zakodowaniu etykiet wystąpią wartości spoza zbioru {1, 2}.
    """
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
    """
    Wczytuje dane tablicowe przygotowane wcześniej przez split_save_data_basemodel.

    Args:
        processed_dir: katalog z zapisanymi plikami Parquet.

    Returns:
        Krotka (X_train, y_train, X_test, y_test), w której X_train i X_test to ramki
        danych z kolumnami txId, time_stamp i 165 cechami, a y_train i y_test to serie
        etykiet (1 - nielegalna, 0 - legalna). Część ucząca obejmuje kroki 1-34,
        a testowa kroki 35-49.
    """
    X_train = pd.read_parquet(os.path.join(processed_dir, "X_train.parquet"))
    y_train = pd.read_parquet(os.path.join(processed_dir, "y_train.parquet"))["type"]
    X_test = pd.read_parquet(os.path.join(processed_dir, "X_test.parquet"))
    y_test = pd.read_parquet(os.path.join(processed_dir, "y_test.parquet"))["type"]

    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    split_save_data_basemodel()