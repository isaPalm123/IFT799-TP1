from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "dataTp2.csv"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(DATA_FILE)

features = [
    "valence_intensity",
    "fear_intensity",
    "anger_intensity",
    "happiness_intensity",
    "sadness_intensity",
]

X = df[features].copy()



scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



results = []

print("=" * 70)
print("IFT799 - TP2 : SÉLECTION DU NOMBRE DE CLUSTERS K-MEANS")
print("=" * 70)

for k in range(3, 11):

    print(f"\nTest K = {k}")

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20,
    )

    labels = model.fit_predict(X_scaled)

    silhouette = silhouette_score(
        X_scaled,
        labels,
        sample_size=10000,
        random_state=42,
    )

    calinski = calinski_harabasz_score(
        X_scaled,
        labels,
    )

    inertia = model.inertia_

    results.append(
        {
            "K": k,
            "Silhouette": silhouette,
            "Calinski_Harabasz": calinski,
            "Inertia": inertia,
        }
    )

    print(f"Silhouette        : {silhouette:.4f}")
    print(f"Calinski-Harabasz : {calinski:.2f}")
    print(f"Inertia           : {inertia:.2f}")



results_df = pd.DataFrame(results)

output_csv = TABLES_DIR / "kmeans_model_selection.csv"
results_df.to_csv(output_csv, index=False)



best_silhouette = results_df.loc[
    results_df["Silhouette"].idxmax()
]

best_calinski = results_df.loc[
    results_df["Calinski_Harabasz"].idxmax()
]

print("\n" + "=" * 70)
print("MEILLEURS RÉSULTATS")
print("=" * 70)

print(
    f"Meilleur K selon Silhouette : "
    f"K={int(best_silhouette['K'])} "
    f"({best_silhouette['Silhouette']:.4f})"
)

print(
    f"Meilleur K selon Calinski-Harabasz : "
    f"K={int(best_calinski['K'])} "
    f"({best_calinski['Calinski_Harabasz']:.2f})"
)



plt.figure(figsize=(8, 5))

plt.plot(
    results_df["K"],
    results_df["Silhouette"],
    marker="o",
)

plt.xlabel("Nombre de clusters K")
plt.ylabel("Score Silhouette")
plt.title("K-means - Score Silhouette selon K")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "kmeans_silhouette_by_k.png",
    dpi=200,
)

plt.close()



plt.figure(figsize=(8, 5))

plt.plot(
    results_df["K"],
    results_df["Calinski_Harabasz"],
    marker="o",
)

plt.xlabel("Nombre de clusters K")
plt.ylabel("Indice Calinski-Harabasz")
plt.title("K-means - Indice Calinski-Harabasz selon K")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "kmeans_calinski_by_k.png",
    dpi=200,
)

plt.close()



plt.figure(figsize=(8, 5))

plt.plot(
    results_df["K"],
    results_df["Inertia"],
    marker="o",
)

plt.xlabel("Nombre de clusters K")
plt.ylabel("Inertie")
plt.title("K-means - Inertie selon K")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "kmeans_inertia_by_k.png",
    dpi=200,
)

plt.close()


print("\nRésultats sauvegardés dans :")
print(output_csv)

print("\nFigures générées :")
print("kmeans_silhouette_by_k.png")
print("kmeans_calinski_by_k.png")
print("kmeans_inertia_by_k.png")