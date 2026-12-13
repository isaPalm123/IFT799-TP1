
# IFT799 - Science de données
# TP3 - Systèmes de recommandation
# Automne 2026
# Isabella Palm - PALI1201
# Marc-Olivier Gonzalez Rubio - GONM3104

from pathlib import Path

import pandas as pd
import numpy as np


# ---------------------------------------------------------
# 1. Chemins
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
TABLES = ROOT / "output" / "tables"

TABLES.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 70)
print("IFT799 - TP3 : PRÉPARATION DES DONNÉES")
print("=" * 70)


# ---------------------------------------------------------
# 2. Construction de la matrice de contenu C
# ---------------------------------------------------------

movies = pd.read_csv(DATA / "movies1.csv")

C = movies["genres"].str.get_dummies(sep="|")

C.insert(
    0,
    "movieId",
    movies["movieId"]
)

C.to_csv(
    DATA / "matrice_C.csv",
    index=False
)

print("\nMatrice de contenu C")
print("Nombre de films :", len(C))
print("Nombre de genres :", C.shape[1] - 1)

print("\nAperçu :")
print(C.head())


# ---------------------------------------------------------
# 3. Division aléatoire 80/20
# ---------------------------------------------------------

input_file = DATA / "ratings1.csv"

train_file = DATA / "ratings_apprentissage.csv"
test_file = DATA / "ratings_evaluation.csv"

for file in [train_file, test_file]:
    if file.exists():
        file.unlink()

rng = np.random.default_rng(RANDOM_STATE)

# Nombre exact d'évaluations après nettoyage
summary = pd.read_csv(
    TABLES / "cleaning_summary.csv"
)

total_ratings = int(
    summary.loc[0, "ratings_conserves"]
)

n_test = round(total_ratings * 0.20)
n_train = total_ratings - n_test

# Sélection aléatoire sans remise des lignes d'évaluation
test_indices = rng.choice(
    total_ratings,
    size=n_test,
    replace=False
)

test_mask = np.zeros(
    total_ratings,
    dtype=bool
)

test_mask[test_indices] = True

del test_indices

train_count = 0
test_count = 0

train_users = set()
test_users = set()

train_movies = set()
test_movies = set()

offset = 0

print("\nDivision aléatoire des évaluations...")

chunks = pd.read_csv(
    input_file,
    chunksize=1_000_000,
    dtype={
        "userId": "int32",
        "movieId": "int32",
        "rating": "int8",
        "timestamp": "int64"
    }
)

for i, chunk in enumerate(chunks, start=1):

    size = len(chunk)

    mask = test_mask[offset:offset + size]

    train = chunk.loc[~mask]
    test = chunk.loc[mask]

    train.to_csv(
        train_file,
        mode="a",
        header=(i == 1),
        index=False
    )

    test.to_csv(
        test_file,
        mode="a",
        header=(i == 1),
        index=False
    )

    train_count += len(train)
    test_count += len(test)

    train_users.update(train["userId"].unique())
    test_users.update(test["userId"].unique())

    train_movies.update(train["movieId"].unique())
    test_movies.update(test["movieId"].unique())

    offset += size

    print(
        f"Bloc {i:02d} | "
        f"Apprentissage : {train_count:,} | "
        f"Évaluation : {test_count:,}"
    )


# ---------------------------------------------------------
# 4. Vérification
# ---------------------------------------------------------

assert train_count == n_train
assert test_count == n_test
assert train_count + test_count == total_ratings

unknown_users = test_users - train_users
unknown_movies = test_movies - train_movies


# ---------------------------------------------------------
# 5. Résumé
# ---------------------------------------------------------

results = pd.DataFrame(
    [
        {
            "ensemble": "Apprentissage",
            "evaluations": train_count,
            "utilisateurs": len(train_users),
            "films": len(train_movies),
            "proportion": train_count / total_ratings
        },
        {
            "ensemble": "Evaluation",
            "evaluations": test_count,
            "utilisateurs": len(test_users),
            "films": len(test_movies),
            "proportion": test_count / total_ratings
        }
    ]
)

results.to_csv(
    TABLES / "train_test_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("RÉSUMÉ FINAL")
print("=" * 70)

print(results.to_string(index=False))

print(
    "\nUtilisateurs d'évaluation absents "
    "de l'apprentissage :",
    len(unknown_users)
)

print(
    "Films d'évaluation absents "
    "de l'apprentissage :",
    len(unknown_movies)
)

print("\nPréparation terminée avec succès.")
