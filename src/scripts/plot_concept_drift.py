"""
Wykres dryfu koncepcji na zbiorze Elliptic (kroki testowe 35-49).

Górny panel:  PR-AUC w kolejnych krokach (średnia z ziaren, cieniowanie = ±1 odch. std.)
              + poziom klasyfikatora losowego (odsetek transakcji nielegalnych).
Dolny panel:  odsetek transakcji nielegalnych w każdym kroku.

Dane wejściowe: outputs/metrics/multiseed_per_step.csv (z evaluate_multiseed.py).

Uruchomienie z katalogu głównego projektu:
    python3 src/scripts/plot_concept_drift.py
    python3 src/scripts/plot_concept_drift.py --input sciezka.csv --output wykres
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SHIFT_STEP = 43  # zamknięcie rynku darknetowego

# (algorytm, wariant, etykieta, kolor, znacznik) - kolejność = kolejność w legendzie.
# Kolory: zwalidowana paleta kategoryczna (sloty 1-5), znaczniki jako drugie kodowanie.
SERIES = [
    ("XGBoost",   "Retrained", "XGBoost – ponowne trenowanie", "#257de0", "o"),
    ("XGBoost",   "Batch",     "XGBoost – offline",            "#f47230", "s"),
    ("XGBoost",   "Online",    "XGBoost – przyrostowy",        "#00b894", "^"),
    ("LogReg",    "Online",    "Regresja – przyrostowa",       "#f2a600", "D"),
    ("GraphSAGE", "Online",    "GraphSAGE – przyrostowy",      "#ee7fac", "v"),
]

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SHADE = "#f2f2f2"
BASELINE = "#8c8c8c"
BAR = "#9c9c9c"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path.cwd()
    p = argparse.ArgumentParser(description="Wykres PR-AUC krok po kroku (dryf koncepcji).")
    p.add_argument("--input", type=Path, default=root / "outputs" / "metrics" / "multiseed_per_step.csv")
    p.add_argument("--output", type=Path, default=root / "outputs" / "figures" / "concept_drift_pr_auc")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)

    required = {"algorithm", "variant", "seed", "time_stamp", "pr_auc", "n_illicit", "n_samples"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Brak kolumn w {args.input}: {sorted(missing)}")

    stats = (
        df.groupby(["algorithm", "variant", "time_stamp"])["pr_auc"]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Odsetek transakcji nielegalnych - identyczny dla każdego modelu i ziarna, bierzemy jeden przebieg
    first = df.groupby("time_stamp", as_index=False).first().sort_values("time_stamp")
    steps = first["time_stamp"].to_numpy()
    prevalence = (first["n_illicit"] / first["n_samples"]).to_numpy()

    plt.rcParams.update({
        "font.size": 13,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
    })
    fig, (ax, ax_bar) = plt.subplots(
        2, 1, figsize=(13, 7.5), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.08},
    )

    for a in (ax, ax_bar):
        a.axvspan(SHIFT_STEP - 0.5, steps.max() + 0.5, color=SHADE, zorder=0)
        a.axvline(SHIFT_STEP - 0.5, color=TEXT_SECONDARY, ls="--", lw=1.2, zorder=1)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID, lw=0.8, zorder=0)

    # --- Górny panel: PR-AUC ---
    end_labels = []  # (y, tekst) - etykiety bezpośrednie rozsuwane później, żeby się nie nakładały
    for alg, var, label, color, marker in SERIES:
        d = stats[(stats.algorithm == alg) & (stats.variant == var)].sort_values("time_stamp")
        if d.empty:
            print(f"[WARN] Brak danych dla {alg} / {var} - pomijam.")
            continue
        std = d["std"].fillna(0)
        ax.fill_between(d.time_stamp, d["mean"] - std, d["mean"] + std, color=color, alpha=0.15, lw=0, zorder=2)
        ax.plot(d.time_stamp, d["mean"], color=color, lw=2, marker=marker, ms=8,
                mec="white", mew=1.5, label=label, zorder=3)
        end_labels.append([d["mean"].iloc[-1], label.replace(" – ", "\n")])

    # Rozsunięcie etykiet bezpośrednich: minimalny odstęp w pionie
    min_gap = 0.11
    end_labels.sort(key=lambda e: e[0])
    for i in range(1, len(end_labels)):
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + min_gap)
    overflow = end_labels[-1][0] - 1.0 if end_labels else 0
    if overflow > 0:
        for e in end_labels:
            e[0] -= overflow
    for y, text in end_labels:
        ax.text(steps.max() + 0.3, y, text, va="center", fontsize=10, color=TEXT_PRIMARY)

    ax.plot(steps, prevalence, color=BASELINE, ls=":", lw=2, label="klasyfikator losowy", zorder=2)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("PR-AUC")
    ax.set_title("Skuteczność modeli w kolejnych krokach testowych (średnia z 5 ziaren, cieniowanie = ±1 odch. std.)",
                 loc="left", fontsize=14, color=TEXT_PRIMARY, pad=62)
    ax.text(SHIFT_STEP - 0.35, 1.02, "zamknięcie rynku\ndarknetowego", va="top",
            fontsize=11, color=TEXT_PRIMARY)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=10.5, frameon=False)

    # --- Dolny panel: odsetek transakcji nielegalnych ---
    ax_bar.bar(steps, prevalence * 100, width=0.7, color=BAR, zorder=2)
    for x, v in zip(steps, prevalence * 100):
        ax_bar.text(x, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT_SECONDARY)
    ax_bar.set_ylim(0, max(prevalence * 100) * 1.35)
    ax_bar.set_ylabel("% nielegalnych")
    ax_bar.set_xlabel("Krok czasowy")
    ax_bar.set_xticks(steps)
    ax_bar.set_xlim(steps.min() - 0.6, steps.max() + 2.4)  # miejsce na etykiety linii

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = args.output.with_suffix(f".{ext}")
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"Zapisano: {out}")


if __name__ == "__main__":
    main()