
# IFT799 - Science de données
# TP3 - Systèmes de recommandation
# Automne 2026
# Isabella Palm - PALI1201
# Marc-Olivier Gonzalez Rubio - GONM3104

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. Chemins
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
FIGURES = ROOT / "output" / "figures"
TABLES = ROOT / "output" / "tables"

FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("IFT799 - TP3 : EXPLORATION ET NETTOYAGE")
print("=" * 70)


# ---------------------------------------------------------
# 2. Exploration des films
# ---------------------------------------------------------

movies = pd.read_csv(DATA / "movies.csv")

print("\nNombre initial de films :", len(movies))
print("\nColonnes :", movies.columns.tolist())
print("\nValeurs manquantes :")
print(movies.isna().sum())


# ---------------------------------------------------------
# 3. Supprimer les films sans genre
# ---------------------------------------------------------

movies1 = movies[
    movies["genres"].notna()
    & (movies["genres"] != "(no genres listed)")
].copy()

valid_movies = set(movies1["movieId"])

print("\nFilms conservés :", len(movies1))
print("Films supprimés :", len(movies) - len(movies1))

movies1.to_csv(DATA / "movies1.csv", index=False)


# ---------------------------------------------------------
# 4. Statistiques par genre
# ---------------------------------------------------------

genre_counts = (
    movies1["genres"]
    .str.split("|", regex=False)
    .explode()
    .value_counts()
)

print("\nNombre de films par genre :")
print(genre_counts)

genre_counts.rename_axis("Genre").reset_index(
    name="Nombre_films"
).to_csv(
    TABLES / "genre_statistics.csv",
    index=False
)

plt.figure(figsize=(12, 6))

genre_counts.plot(
    kind="bar",
    color="steelblue",
    edgecolor="black"
)

plt.title("Nombre de films par genre")
plt.xlabel("Genre")
plt.ylabel("Nombre de films")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURES / "distribution_genres.png",
    dpi=200
)

plt.close()


# ---------------------------------------------------------
# 5. Nettoyage des évaluations par blocs
# ---------------------------------------------------------

input_file = DATA / "ratings.csv"
output_file = DATA / "ratings1.csv"

if output_file.exists():
    output_file.unlink()

total_ratings = 0
kept_ratings = 0
modified_ratings = 0

users = set()
rated_movies = set()

rating_counts = pd.Series(
    0,
    index=[1, 2, 3, 4, 5],
    dtype="int64"
)

print("\nNettoyage des évaluations...")

chunks = pd.read_csv(
    input_file,
    chunksize=1_000_000,
    dtype={
        "userId": "int32",
        "movieId": "int32",
        "rating": "float32",
        "timestamp": "int64"
    }
)

for i, chunk in enumerate(chunks, start=1):

    total_ratings += len(chunk)

    chunk = chunk[
        chunk["movieId"].isin(valid_movies)
    ].copy()

    original = chunk["rating"].copy()

    # Conversions demandées dans l'énoncé :
    # 5.5 -> 5, 4.5 -> 4, 3.5 -> 3,
    # 2.5 -> 2, 1.5 -> 1, 0.5 -> 1

    chunk["rating"] = (
        np.floor(chunk["rating"])
        .clip(1, 5)
        .astype("int8")
    )

    modified_ratings += int(
        (original != chunk["rating"]).sum()
    )

    kept_ratings += len(chunk)

    users.update(chunk["userId"].unique())
    rated_movies.update(chunk["movieId"].unique())

    rating_counts = rating_counts.add(
        chunk["rating"].value_counts(),
        fill_value=0
    ).astype("int64")

    chunk.to_csv(
        output_file,
        mode="a",
        header=(i == 1),
        index=False
    )

    print(
        f"Bloc {i:02d} | "
        f"Évaluations traitées : {total_ratings:,}"
    )


# ---------------------------------------------------------
# 6. Résumé final
# ---------------------------------------------------------

summary = {
    "films_initiaux": len(movies),
    "films_conserves": len(movies1),
    "films_supprimes": len(movies) - len(movies1),
    "ratings_initiaux": total_ratings,
    "ratings_conserves": kept_ratings,
    "ratings_supprimes": total_ratings - kept_ratings,
    "ratings_modifies": modified_ratings,
    "utilisateurs": len(users),
    "films_evalues": len(rated_movies),
}

print("\n" + "=" * 70)
print("RÉSUMÉ FINAL")
print("=" * 70)

for key, value in summary.items():
    print(f"{key:25s} : {value:,}")

print("\nDistribution des évaluations après nettoyage :")
print(rating_counts)

pd.DataFrame([summary]).to_csv(
    TABLES / "cleaning_summary.csv",
    index=False
)

rating_counts.rename_axis("Rating").reset_index(
    name="Nombre"
).to_csv(
    TABLES / "rating_distribution.csv",
    index=False
)

print("\nNettoyage terminé avec succès.")
