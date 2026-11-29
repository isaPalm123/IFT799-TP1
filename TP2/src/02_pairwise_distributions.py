from pathlib import Path
from itertools import combinations

import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "dataTp2.csv"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

df = pd.read_csv(DATA_FILE)

features = [
    "valence_intensity",
    "fear_intensity",
    "anger_intensity",
    "happiness_intensity",
    "sadness_intensity",
]

sentiment_labels = {
    -1: "Négatif",
    0: "Neutre",
    1: "Positif",
}


# ---------------------------------------------------------
# Generate all feature pairs
# ---------------------------------------------------------

pairs = list(combinations(features, 2))

print("=" * 70)
print("IFT799 - TP2 : ANALYSE DES DISTRIBUTIONS PAR PAIRES")
print("=" * 70)

print(f"\nNombre de variables : {len(features)}")
print(f"Nombre de paires    : {len(pairs)}")


# ---------------------------------------------------------
# Generate one figure per pair
# Each figure contains one 2D histogram per sentiment
# ---------------------------------------------------------

for i, (x_col, y_col) in enumerate(pairs, start=1):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.5),
        sharex=True,
        sharey=True,
    )

    for ax, sentiment in zip(axes, [-1, 0, 1]):

        subset = df[df["sentiment"] == sentiment]

        hist = ax.hist2d(
            subset[x_col],
            subset[y_col],
            bins=35,
            cmap="viridis",
        )

        ax.set_title(
            f"Sentiment {sentiment_labels[sentiment]}"
        )

        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)

        fig.colorbar(
            hist[3],
            ax=ax,
            label="Fréquence",
        )

    fig.suptitle(
        f"Distribution conjointe : {x_col} vs {y_col}",
        fontsize=14,
    )

    plt.tight_layout()

    filename = (
        f"hist_pair_{i:02d}_"
        f"{x_col.replace('_intensity', '')}_"
        f"{y_col.replace('_intensity', '')}.png"
    )

    output_path = FIGURES_DIR / filename

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"{i:02d}/10 -> {filename}")


print("\n10 figures générées avec succès.")
print(f"Dossier : {FIGURES_DIR}")