
# IFT799 - Science de données
# TP3 - Systèmes de recommandation
# Automne 2026
# Isabella Palm - PALI1201
# Marc-Olivier Gonzalez Rubio - GONM3104

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

start = time.time()

print("=" * 70)
print("IFT799 - TP3 : FILTRAGE BASÉ SUR LE CONTENU")
print("=" * 70)


# ---------------------------------------------------------
# 1. Chargement des profils et de la matrice C
# ---------------------------------------------------------

P = pd.read_csv(DATA / "matrice_P.csv")
C = pd.read_csv(DATA / "matrice_C.csv")

P = P.sort_values("userId").reset_index(drop=True)
C = C.sort_values("movieId").reset_index(drop=True)

genres = C.columns.drop("movieId").tolist()

user_ids = P["userId"].to_numpy()
movie_ids = C["movieId"].to_numpy()

X = P[genres].to_numpy(dtype=np.float32)
content = C[genres].to_numpy(dtype=np.float32)

print("\nDimensions de P :", X.shape)
print("Dimensions de C :", content.shape)


# ---------------------------------------------------------
# 2. Sélection du nombre de clusters
# ---------------------------------------------------------

results = []
best_score = -np.inf
best_k = None
best_labels = None
best_centers = None

print("\nRecherche du nombre optimal de clusters...")

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )

    labels = model.fit_predict(X)

    score = silhouette_score(
        X,
        labels,
        sample_size=10000,
        random_state=RANDOM_STATE
    )

    results.append({
        "K": k,
        "Silhouette": score,
        "Inertia": model.inertia_
    })

    print(
        f"K={k:2d} | "
        f"Silhouette={score:.6f} | "
        f"Inertie={model.inertia_:.2f}",
        flush=True
    )

    if score > best_score:

        best_score = score
        best_k = k
        best_labels = labels.copy()
        best_centers = model.cluster_centers_.copy()


selection = pd.DataFrame(results)

selection.to_csv(
    TABLES / "content_cluster_selection.csv",
    index=False
)

print("\nK optimal :", best_k)
print("Meilleure Silhouette :", best_score)


# ---------------------------------------------------------
# 3. Visualisation de la sélection de K
# ---------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    selection["K"],
    selection["Silhouette"],
    marker="o"
)

plt.axvline(
    best_k,
    color="gray",
    linestyle="--",
    label=f"K optimal = {best_k}"
)

plt.xlabel("Nombre de clusters K")
plt.ylabel("Score Silhouette")
plt.title("Sélection du nombre de clusters")
plt.xticks(range(2, 11))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "content_silhouette.png",
    dpi=200
)

plt.close()


# ---------------------------------------------------------
# 4. Description des clusters
# ---------------------------------------------------------

cluster_sizes = np.bincount(
    best_labels,
    minlength=best_k
)

cluster_summary = pd.DataFrame({
    "cluster": np.arange(best_k),
    "utilisateurs": cluster_sizes,
    "proportion": cluster_sizes / len(X)
})

cluster_summary.to_csv(
    TABLES / "content_cluster_sizes.csv",
    index=False
)

centers = pd.DataFrame(
    best_centers,
    columns=genres
)

centers.index.name = "cluster"

centers.to_csv(
    TABLES / "content_cluster_centers.csv"
)

print("\nDistribution des utilisateurs :")
print(cluster_summary.to_string(index=False))


# ---------------------------------------------------------
# 5. Préférences par genre dans chaque cluster
# ---------------------------------------------------------

n_users = len(user_ids)
n_genres = len(genres)

user_sum = np.zeros(n_users, dtype=np.float64)
user_count = np.zeros(n_users, dtype=np.int64)

genre_sum = np.zeros(
    (best_k, n_genres),
    dtype=np.float64
)

genre_count = np.zeros(
    (best_k, n_genres),
    dtype=np.float64
)

cluster_rating_sum = np.zeros(
    best_k,
    dtype=np.float64
)

cluster_rating_count = np.zeros(
    best_k,
    dtype=np.int64
)

dtype = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32"
}

print("\nCalcul des préférences par genre...")

# Première lecture : moyennes individuelles

for chunk in pd.read_csv(
    DATA / "ratings_apprentissage.csv",
    usecols=["userId", "movieId", "rating"],
    dtype=dtype,
    chunksize=500000
):

    u = np.searchsorted(
        user_ids,
        chunk["userId"].to_numpy()
    )

    r = chunk["rating"].to_numpy()

    user_sum += np.bincount(
        u,
        weights=r,
        minlength=n_users
    )

    user_count += np.bincount(
        u,
        minlength=n_users
    )

user_means = user_sum / np.maximum(
    user_count, 1
)

global_mean = user_sum.sum() / user_count.sum()


# Deuxième lecture : préférences centrées par cluster

processed = 0

for chunk in pd.read_csv(
    DATA / "ratings_apprentissage.csv",
    usecols=["userId", "movieId", "rating"],
    dtype=dtype,
    chunksize=500000
):

    u = np.searchsorted(
        user_ids,
        chunk["userId"].to_numpy()
    )

    m = np.searchsorted(
        movie_ids,
        chunk["movieId"].to_numpy()
    )

    r = chunk["rating"].to_numpy()
    clusters = best_labels[u]

    residuals = r - user_means[u]
    movie_genres = content[m]

    for g in range(n_genres):

        weights = movie_genres[:, g]

        genre_sum[:, g] += np.bincount(
            clusters,
            weights=weights * residuals,
            minlength=best_k
        )

        genre_count[:, g] += np.bincount(
            clusters,
            weights=weights,
            minlength=best_k
        )

    processed += len(chunk)

    print(
        f"Apprentissage traité : {processed:,}",
        flush=True
    )


# Régularisation des préférences par genre

genre_bias = genre_sum / (
    genre_count + 20.0
)

genre_bias_df = pd.DataFrame(
    genre_bias,
    columns=genres
)

genre_bias_df.index.name = "cluster"

genre_bias_df.to_csv(
    TABLES / "content_genre_preferences.csv"
)


# ---------------------------------------------------------
# 6. Estimation des évaluations
# ---------------------------------------------------------

absolute_error = 0.0
squared_error = 0.0

baseline_absolute_error = 0.0
baseline_squared_error = 0.0

evaluated = 0

print("\nÉvaluation du système...")

for chunk in pd.read_csv(
    DATA / "ratings_evaluation.csv",
    usecols=["userId", "movieId", "rating"],
    dtype=dtype,
    chunksize=500000
):

    u = np.searchsorted(
        user_ids,
        chunk["userId"].to_numpy()
    )

    m = np.searchsorted(
        movie_ids,
        chunk["movieId"].to_numpy()
    )

    real_ratings = chunk["rating"].to_numpy()

    clusters = best_labels[u]

    movie_genres = content[m]

    biases = genre_bias[clusters]

    genre_totals = movie_genres.sum(axis=1)

    adjustment = (
        biases * movie_genres
    ).sum(axis=1) / np.maximum(
        genre_totals, 1
    )

    baseline = user_means[u]

    predictions = np.clip(
        baseline + adjustment,
        1.0,
        5.0
    )

    errors = predictions - real_ratings
    baseline_errors = baseline - real_ratings

    absolute_error += np.abs(errors).sum()
    squared_error += np.square(errors).sum()

    baseline_absolute_error += np.abs(
        baseline_errors
    ).sum()

    baseline_squared_error += np.square(
        baseline_errors
    ).sum()

    evaluated += len(chunk)

    print(
        f"Évaluations : {evaluated:,} | "
        f"MAE : {absolute_error / evaluated:.4f}",
        flush=True
    )


# ---------------------------------------------------------
# 7. Résultats
# ---------------------------------------------------------

summary = {
    "methode": "Filtrage par contenu - K-means",
    "evaluations": evaluated,
    "K_optimal": best_k,
    "Silhouette": best_score,
    "MAE": absolute_error / evaluated,
    "RMSE": np.sqrt(squared_error / evaluated),
    "MAE_baseline_utilisateur":
        baseline_absolute_error / evaluated,
    "RMSE_baseline_utilisateur":
        np.sqrt(baseline_squared_error / evaluated),
    "temps_secondes": time.time() - start
}

pd.DataFrame([summary]).to_csv(
    TABLES / "content_filtering_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("RÉSUMÉ FINAL")
print("=" * 70)

for key, value in summary.items():
    print(f"{key:30s} : {value}")

print("\nFiltrage par contenu terminé.")
