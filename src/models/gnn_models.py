"""
Architektury sieci GraphSAGE wykorzystywane w eksperymentach.

Moduł zawiera dwuwarstwową sieć GraphSAGE, głębszą sieć z połączeniami resztkowymi
oraz funkcję tworzącą model na podstawie nazwy architektury. Obie sieci zwracają
nieznormalizowane wyniki (logity) dla każdej klasy; prawdopodobieństwa wyznaczane są
poza modelem funkcją softmax.
"""

import torch
from torch.nn import BatchNorm1d
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGEModel(torch.nn.Module):
    """
    Dwuwarstwowa sieć GraphSAGE (architektura "2-Layer-Base").

    Pierwsza warstwa SAGEConv odwzorowuje cechy wejściowe na reprezentację ukrytą,
    po której stosowane są normalizacja wsadowa, funkcja ReLU i dropout. Druga warstwa
    SAGEConv zwraca wynik dla każdej klasy. Każdy wierzchołek otrzymuje w ten sposób
    informację od sąsiadów odległych o co najwyżej dwie krawędzie.

    Args:
        in_channels: liczba cech wejściowych wierzchołka.
        hidden_channels: rozmiar reprezentacji ukrytej.
        out_channels: liczba klas.
        dropout: prawdopodobieństwo wyzerowania elementu reprezentacji podczas uczenia.
        aggr: funkcja agregacji informacji od sąsiadów ("mean" lub "max").
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
        aggr: str = "mean",
    ) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr=aggr)
        self.bn1 = BatchNorm1d(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels, aggr=aggr)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Oblicza wyniki klas dla wszystkich wierzchołków grafu.

        Args:
            x: macierz cech wierzchołków o wymiarach [liczba wierzchołków, in_channels].
            edge_index: lista krawędzi o wymiarach [2, liczba krawędzi].

        Returns:
            Logity o wymiarach [liczba wierzchołków, out_channels].
        """
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class DeepGraphSAGEModel(torch.nn.Module):
    """
    Wielowarstwowa sieć GraphSAGE z połączeniami resztkowymi (architektura
    "3-Layer-Residual" dla num_layers = 3).

    Pierwsza warstwa odwzorowuje cechy wejściowe na reprezentację ukrytą. W warstwach
    pośrednich wynik warstwy jest dodawany do jej wejścia (połączenie resztkowe), co
    ułatwia uczenie głębszej sieci i ogranicza nadmierne wygładzanie reprezentacji.
    Po każdej warstwie oprócz ostatniej stosowane są normalizacja wsadowa, funkcja ReLU
    i dropout. Ostatnia warstwa zwraca wynik dla każdej klasy.

    Args:
        in_channels: liczba cech wejściowych wierzchołka.
        hidden_channels: rozmiar reprezentacji ukrytej.
        out_channels: liczba klas.
        num_layers: liczba warstw SAGEConv (co najmniej 2).
        dropout: prawdopodobieństwo wyzerowania elementu reprezentacji podczas uczenia.
        aggr: funkcja agregacji informacji od sąsiadów ("mean" lub "max").

    Raises:
        ValueError: gdy num_layers jest mniejsze niż 2.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 3,
        dropout: float = 0.5,
        aggr: str = "mean",
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("Parametr num_layers musi być równy co najmniej 2.")

        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()

        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggr))
        self.bns.append(BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
            self.bns.append(BatchNorm1d(hidden_channels))

        self.convs.append(SAGEConv(hidden_channels, out_channels, aggr=aggr))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Oblicza wyniki klas dla wszystkich wierzchołków grafu.

        Args:
            x: macierz cech wierzchołków o wymiarach [liczba wierzchołków, in_channels].
            edge_index: lista krawędzi o wymiarach [2, liczba krawędzi].

        Returns:
            Logity o wymiarach [liczba wierzchołków, out_channels].
        """
        x = self.convs[0](x, edge_index)
        x = self.bns[0](x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        for i in range(1, self.num_layers - 1):
            h = self.convs[i](x, edge_index)
            h = self.bns[i](h)
            x = F.relu(x + h)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.convs[-1](x, edge_index)
        return x


def build_graphsage_model(
    arch_name: str,
    in_channels: int,
    hidden_channels: int = 64,
    out_channels: int = 2,
    dropout: float = 0.5,
    aggr: str = "mean",
) -> torch.nn.Module:
    """
    Tworzy model GraphSAGE o wskazanej architekturze.

    Args:
        arch_name: nazwa architektury - "2-Layer-Base" (GraphSAGEModel)
            lub "3-Layer-Residual" (DeepGraphSAGEModel z trzema warstwami).
        in_channels: liczba cech wejściowych wierzchołka.
        hidden_channels: rozmiar reprezentacji ukrytej.
        out_channels: liczba klas.
        dropout: prawdopodobieństwo wyzerowania elementu reprezentacji podczas uczenia.
        aggr: funkcja agregacji informacji od sąsiadów ("mean" lub "max").

    Returns:
        Niewytrenowany model GraphSAGE.

    Raises:
        ValueError: gdy podano nieznaną nazwę architektury.
    """
    if arch_name == "2-Layer-Base":
        return GraphSAGEModel(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            dropout=dropout,
            aggr=aggr,
        )
    if arch_name == "3-Layer-Residual":
        return DeepGraphSAGEModel(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=3,
            dropout=dropout,
            aggr=aggr,
        )
    raise ValueError(f"Nieznana architektura: {arch_name}")
   