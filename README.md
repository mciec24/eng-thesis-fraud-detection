# Wykrywanie nielegalnych transakcji w zbiorze Elliptic: uczenie wsadowe a przyrostowe

Kod źródłowy do pracy inżynierskiej. Projekt porównuje dwa paradygmaty uczenia,
**wsadowy** i **przyrostowy**, w zadaniu wykrywania nielegalnych transakcji
w sieci Bitcoin na zbiorze [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).
Porównanie obejmuje trzy rodziny metod:

- **regresję logistyczną** (scikit-learn),
- **XGBoost**,
- **GraphSAGE**, czyli grafową sieć neuronową (PyTorch Geometric).

Każdy algorytm oceniany jest w czterech wariantach:

| Wariant | Nazwa w kodzie | Opis |
|---|---|---|
| wsadowy statyczny | `Batch` | model uczony raz na krokach 1–34, bez aktualizacji |
| wsadowy z ponownym trenowaniem | `Retrained` | przed każdym krokiem testowym model uczony od początku na wszystkich wcześniejszych krokach |
| przyrostowy z aktualizacją | `Online` | schemat *test-then-train*: predykcja kroku, potem douczenie na jego etykietach |
| przyrostowy zamrożony | `Frozen` | model przyrostowy po kroku 34, bez dalszych aktualizacji |

## Protokół eksperymentów

Zbiór dzielony jest chronologicznie według 49 kroków czasowych:

| Kroki | Zastosowanie |
|---|---|
| 1–28 | dobór hiperparametrów (czasowa walidacja krzyżowa lub ocena sekwencyjna na blokach 17–19, 20–22, 23–25, 26–28; kryterium PR-AUC) |
| 29–34 | dobór progu decyzyjnego maksymalizującego F1 |
| 35–49 | ocena końcowa (osobno także kroki 35–42 i 43–49, czyli przed zmianą rozkładu w kroku 43 i po niej) |

Wyniki końcowe są średnimi z 20 przebiegów z ziarnami 2–21. Żaden model nie stosuje
ważenia klas. Niezbalansowanie klas uwzględniono poprzez wybór miary oceny (PR-AUC)
i dobór progu.

## Struktura repozytorium

```
eng-thesis-fraud-detection/
├── data/                 dane wejściowe zbioru Elliptic (do pobrania, patrz niżej)
├── outputs/              tworzony przez skrypty: modele, hiperparametry, wyniki CSV
├── src/
│   ├── data/             wczytanie danych, podział czasowy, budowa grafu
│   ├── models/           modele wsadowe, przyrostowe i architektury GraphSAGE
│   ├── training/         strojenie hiperparametrów i ponowne trenowanie
│   ├── evaluation/       miary jakości i dobór progu
│   └── scripts/          skrypty uruchamiające eksperymenty
└── requirements.txt
```

## Instalacja

Wymagany jest Python 3.10 lub nowszy.

```bash
git clone https://github.com/mciec24/eng-thesis-fraud-detection.git
cd eng-thesis-fraud-detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

GraphSAGE korzysta z karty graficznej NVIDIA, jeśli jest dostępna. W przeciwnym razie
obliczenia wykonywane są na procesorze, co znacznie wydłuża czas działania.

## Dane

Pobierz zbiór [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
z serwisu Kaggle i umieść trzy pliki CSV w katalogu `data/`:

```
data/
├── elliptic_txs_features.csv
├── elliptic_txs_classes.csv
└── elliptic_txs_edgelist.csv
```

## Uruchamianie

Skrypty uruchamia się z katalogu głównego repozytorium, po zainstalowaniu bibliotek
z pliku `requirements.txt`, w następującej kolejności:

1. `run_experiment_*.py`: strojenie hiperparametrów, dobór progu i zapis wybranych
   konfiguracji w katalogu `outputs/models/`;
2. `run_retrained_*.py`: warianty z ponownym trenowaniem, korzystające
   z hiperparametrów zapisanych w poprzednim kroku;
3. `evaluate_multiseed.py`: ocena wszystkich wariantów w 20 przebiegach (ziarna 2–21).

**1. Strojenie hiperparametrów i dobór progu** (warianty `Batch`, `Online` i `Frozen`):

```bash
python3 src/scripts/run_experiment_lr_batch.py
python3 src/scripts/run_experiment_lr_online.py
python3 src/scripts/run_experiment_xgboost.py
python3 src/scripts/run_experiment_xgboost_online.py
python3 src/scripts/run_experiment_graphsage.py
python3 src/scripts/run_experiment_graphsage_online.py
```

Skrypty zapisują wybrane konfiguracje w `outputs/models/`, a wyniki w `outputs/metrics/`.

**2. Warianty z ponownym trenowaniem** (korzystają z hiperparametrów zapisanych w kroku 1):

```bash
python3 src/scripts/run_retrained_lr_batch.py
python3 src/scripts/run_retrained_xgb_batch.py
python3 src/scripts/run_retrained_graphsage.py
```

**3. Ocena wszystkich wariantów w 20 przebiegach:**

```bash
python3 src/scripts/evaluate_multiseed.py --seeds $(seq 2 21)
```

Można ograniczyć ocenę do wybranych algorytmów lub wariantów, np.:

```bash
python3 src/scripts/evaluate_multiseed.py --algorithms xgb --variants retrained online --suffix _xgb
```

Wyniki trafiają do plików `outputs/metrics/multiseed_*.csv`: pojedyncze przebiegi,
wyniki krok po kroku oraz podsumowanie (średnia, odchylenie standardowe i odsetek
przebiegów w przedziale średnia ± 1 odchylenie).

## Najważniejsze wnioski

- Najlepszy wynik osiągnął **XGBoost z ponownym trenowaniem** (F1 ≈ 0,864 na krokach 35–49).
- Po zamknięciu rynku darknetowego w kroku 43 skuteczność wszystkich wariantów bez
  aktualizacji wyraźnie spada.
- Przyrostowy XGBoost, który jedynie dokłada nowe drzewa do istniejącego zespołu,
  nie odzyskuje skuteczności po tej zmianie. Ponowne trenowanie odzyskuje.
- Struktura grafu nie dała GraphSAGE przewagi nad modelami drzewiastymi uczonymi
  na cechach tablicowych.

## Powtarzalność

- Ziarna losowości ustawiane są dla każdego przebiegu, kroku czasowego i podziału
  walidacji krzyżowej.
- Regresja logistyczna wsadowa (L-BFGS) jest deterministyczna, dlatego w ocenie
  wielu przebiegów liczona jest tylko raz.
- Obliczenia GraphSAGE na karcie graficznej nie są w pełni deterministyczne, więc
  wyniki mogą się nieznacznie różnić między uruchomieniami.