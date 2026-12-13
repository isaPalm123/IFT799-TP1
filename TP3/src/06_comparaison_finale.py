
# IFT799 - Science de données
# TP3 - Systèmes de recommandation
# Automne 2026
# Isabella Palm - PALI1201
# Marc-Olivier Gonzalez Rubio - GONM3104

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 1. Chargement des résultats
# ---------------------------------------------------------

collab = pd.read_csv(
    TABLES / "collaborative_filtering_results.csv"
).iloc[0]

content = pd.read_csv(
    TABLES / "content_filtering_results.csv"
).iloc[0]

assert collab["evaluations"] == content["evaluations"]


# ---------------------------------------------------------
# 2. Tableau comparatif
# ---------------------------------------------------------

results = pd.DataFrame([
    {
        "Methode": "Filtrage collaboratif - Pearson",
        "Evaluations": int(collab["evaluations"]),
        "MAE": collab["MAE"],
        "RMSE": collab["RMSE"],
        "Temps_secondes": collab["temps_secondes"]
    },
    {
        "Methode": "Filtrage par contenu - K-means",
        "Evaluations": int(content["evaluations"]),
        "MAE": content["MAE"],
        "RMSE": content["RMSE"],
        "Temps_secondes": content["temps_secondes"]
    },
    {
        "Methode": "Moyenne utilisateur - Baseline",
        "Evaluations": int(content["evaluations"]),
        "MAE": content["MAE_baseline_utilisateur"],
        "RMSE": content["RMSE_baseline_utilisateur"],
        "Temps_secondes": np.nan
    }
])

results.to_csv(
    TABLES / "final_comparison.csv",
    index=False
)

print("=" * 80)
print("IFT799 - TP3 : COMPARAISON FINALE")
print("=" * 80)

print(results.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))


# ---------------------------------------------------------
# 3. Comparaison graphique
# ---------------------------------------------------------

labels = [
    "Collaboratif",
    "Contenu",
    "Baseline"
]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

bars_mae = ax.bar(
    x - width / 2,
    results["MAE"],
    width,
    label="MAE",
    color="steelblue"
)

bars_rmse = ax.bar(
    x + width / 2,
    results["RMSE"],
    width,
    label="RMSE",
    color="lightsteelblue"
)

ax.bar_label(bars_mae, fmt="%.4f", padding=3)
ax.bar_label(bars_rmse, fmt="%.4f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Erreur de prédiction")
ax.set_title("Comparaison des systèmes de recommandation")
ax.set_ylim(0, 1.1)
ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    FIGURES / "comparaison_methodes.png",
    dpi=200
)

plt.close()


# ---------------------------------------------------------
# 4. Analyse des améliorations
# ---------------------------------------------------------

gain_collab = (
    (content["MAE"] - collab["MAE"])
    / content["MAE"]
    * 100
)

gain_content = (
    (
        content["MAE_baseline_utilisateur"]
        - content["MAE"]
    )
    / content["MAE_baseline_utilisateur"]
    * 100
)

print("\nRéduction du MAE :")
print(
    f"Collaboratif vs contenu : "
    f"{gain_collab:.2f} %"
)

print(
    f"Contenu vs baseline : "
    f"{gain_content:.2f} %"
)

print("\nComparaison terminée.")
