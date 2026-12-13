
# IFT799 - Science de données
# TP3 - Systèmes de recommandation
# Automne 2026
# Isabella Palm - PALI1201
# Marc-Olivier Gonzalez Rubio - GONM3104

from pathlib import Path
import time

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from numba import njit, prange


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TABLES = ROOT / "output" / "tables"

TABLES.mkdir(parents=True, exist_ok=True)

K_NEIGHBORS = 20
MIN_COMMON = 3
MAX_CANDIDATES = 100

start = time.time()

print("=" * 70)
print("IFT799 - TP3 : FILTRAGE COLLABORATIF")
print("=" * 70)


# ---------------------------------------------------------
# 1. Chargement des données
# ---------------------------------------------------------

dtype = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32"
}

train = pd.read_csv(
    DATA / "ratings_apprentissage.csv",
    usecols=["userId", "movieId", "rating"],
    dtype=dtype
)

test = pd.read_csv(
    DATA / "ratings_evaluation.csv",
    usecols=["userId", "movieId", "rating"],
    dtype=dtype
)

movies = pd.read_csv(DATA / "movies1.csv")

user_ids = np.sort(train["userId"].unique())
movie_ids = np.sort(movies["movieId"].unique())

n_users = len(user_ids)
n_movies = len(movie_ids)

train_u = np.searchsorted(
    user_ids, train["userId"].to_numpy()
)

train_m = np.searchsorted(
    movie_ids, train["movieId"].to_numpy()
)

test_u = np.searchsorted(
    user_ids, test["userId"].to_numpy()
)

test_m = np.searchsorted(
    movie_ids, test["movieId"].to_numpy()
)

test_r = test["rating"].to_numpy()

print("\nUtilisateurs :", n_users)
print("Films :", n_movies)
print("Évaluations apprentissage :", len(train))
print("Évaluations test :", len(test))


# ---------------------------------------------------------
# 2. Matrices creuses utilisateur-film
# ---------------------------------------------------------

R = csr_matrix(
    (
        train["rating"].to_numpy(),
        (train_u, train_m)
    ),
    shape=(n_users, n_movies),
    dtype=np.float32
)

R.sort_indices()

RT = R.tocsc()
RT.sort_indices()

user_counts = np.diff(R.indptr)

user_means = (
    np.asarray(R.sum(axis=1)).ravel()
    / np.maximum(user_counts, 1)
).astype(np.float32)

movie_counts = np.diff(RT.indptr)

movie_means = (
    np.asarray(R.sum(axis=0)).ravel()
    / np.maximum(movie_counts, 1)
).astype(np.float32)

global_mean = float(train["rating"].mean())

del train, test, train_u, train_m

print("\nMatrices creuses construites.")
print("Moyenne globale :", global_mean)


# ---------------------------------------------------------
# 3. Corrélation de Pearson
# ---------------------------------------------------------

@njit
def pearson(u, v, indptr, indices, values):

    a = indptr[u]
    b = indptr[v]

    end_a = indptr[u + 1]
    end_b = indptr[v + 1]

    n = 0

    sx = 0.0
    sy = 0.0
    sxx = 0.0
    syy = 0.0
    sxy = 0.0

    while a < end_a and b < end_b:

        ma = indices[a]
        mb = indices[b]

        if ma == mb:

            x = values[a]
            y = values[b]

            n += 1

            sx += x
            sy += y
            sxx += x * x
            syy += y * y
            sxy += x * y

            a += 1
            b += 1

        elif ma < mb:
            a += 1

        else:
            b += 1

    if n < MIN_COMMON:
        return 0.0

    numerator = n * sxy - sx * sy

    dx = n * sxx - sx * sx
    dy = n * syy - sy * sy

    if dx <= 0 or dy <= 0:
        return 0.0

    similarity = numerator / np.sqrt(dx * dy)

    # Réduction du poids des corrélations
    # calculées sur peu de films communs
    return similarity * n / (n + 10.0)


# ---------------------------------------------------------
# 4. Prédiction des évaluations
# ---------------------------------------------------------

@njit(parallel=True)
def predict(
    users, movies,
    r_ptr, r_idx, r_data,
    t_ptr, t_idx, t_data,
    user_means, movie_means,
    global_mean
):

    n = len(users)

    predictions = np.empty(n, dtype=np.float32)
    used_neighbors = np.zeros(n, dtype=np.int8)

    for i in prange(n):

        u = users[i]
        m = movies[i]

        begin = t_ptr[m]
        end = t_ptr[m + 1]

        count = end - begin

        best_sims = np.zeros(
            K_NEIGHBORS,
            dtype=np.float64
        )

        best_values = np.zeros(
            K_NEIGHBORS,
            dtype=np.float64
        )

        candidates = min(count, MAX_CANDIDATES)

        for j in range(candidates):

            # Échantillonnage déterministe des candidats
            if count > MAX_CANDIDATES:
                p = begin + (
                    (u * 7919 + j * count // candidates)
                    % count
                )
            else:
                p = begin + j

            v = t_idx[p]

            if v == u:
                continue

            sim = pearson(
                u, v, r_ptr, r_idx, r_data
            )

            if sim <= 0:
                continue

            weakest = np.argmin(best_sims)

            if sim > best_sims[weakest]:

                best_sims[weakest] = sim

                best_values[weakest] = (
                    t_data[p] - user_means[v]
                )

        weight = best_sims.sum()

        if weight > 0:

            prediction = (
                user_means[u]
                + np.sum(
                    best_sims * best_values
                ) / weight
            )

            used_neighbors[i] = 1

        elif count > 0:

            prediction = (
                user_means[u] + movie_means[m]
            ) / 2.0

        else:

            prediction = user_means[u]

        predictions[i] = min(
            5.0, max(1.0, prediction)
        )

    return predictions, used_neighbors


# ---------------------------------------------------------
# 5. Évaluation par blocs
# ---------------------------------------------------------

block_size = 100_000

absolute_error = 0.0
squared_error = 0.0

neighbor_count = 0
evaluated = 0

print("\nDébut des prédictions...")

for begin in range(0, len(test_r), block_size):

    end = min(begin + block_size, len(test_r))

    predictions, flags = predict(
        test_u[begin:end],
        test_m[begin:end],
        R.indptr,
        R.indices,
        R.data,
        RT.indptr,
        RT.indices,
        RT.data,
        user_means,
        movie_means,
        global_mean
    )

    errors = (
        predictions.astype(np.float64)
        - test_r[begin:end]
    )

    absolute_error += np.abs(errors).sum()
    squared_error += np.square(errors).sum()

    neighbor_count += int(flags.sum())
    evaluated += len(errors)

    print(
        f"{evaluated:,}/{len(test_r):,} | "
        f"MAE : {absolute_error / evaluated:.4f} | "
        f"Temps : {time.time() - start:.1f} s",
        flush=True
    )


# ---------------------------------------------------------
# 6. Résultats
# ---------------------------------------------------------

mae = absolute_error / evaluated
rmse = np.sqrt(squared_error / evaluated)

summary = {
    "methode": "Filtrage collaboratif - Pearson",
    "evaluations": evaluated,
    "voisins_max": K_NEIGHBORS,
    "candidats_max": MAX_CANDIDATES,
    "films_communs_min": MIN_COMMON,
    "MAE": mae,
    "RMSE": rmse,
    "couverture_voisinage": neighbor_count / evaluated,
    "temps_secondes": time.time() - start
}

pd.DataFrame([summary]).to_csv(
    TABLES / "collaborative_filtering_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("RÉSUMÉ FINAL")
print("=" * 70)

for key, value in summary.items():
    print(f"{key:25s} : {value}")
