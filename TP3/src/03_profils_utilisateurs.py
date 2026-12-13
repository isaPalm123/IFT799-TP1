
# IFT799 - Science de données
# TP3 - Systèmes de recommandation
# Automne 2026
# Isabella Palm - PALI1201
# Marc-Olivier Gonzalez Rubio - GONM3104

from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
TABLES = ROOT / "output" / "tables"

TABLES.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("IFT799 - TP3 : PROFILS DES UTILISATEURS")
print("=" * 70)


# ---------------------------------------------------------
# 1. Chargement de la matrice C
# ---------------------------------------------------------

C = pd.read_csv(DATA / "matrice_C.csv")

genres = C.columns.drop("movieId").tolist()

C = C.set_index("movieId")

print("\nNombre de films :", len(C))
print("Nombre de genres :", len(genres))


# ---------------------------------------------------------
# 2. Construction des profils par blocs
# ---------------------------------------------------------

profiles = None
total_ratings = 0

chunks = pd.read_csv(
    DATA / "ratings_apprentissage.csv",
    usecols=["userId", "movieId", "rating"],
    chunksize=500_000,
    dtype={
        "userId": "int32",
        "movieId": "int32",
        "rating": "int8"
    }
)

for i, chunk in enumerate(chunks, start=1):

    total_ratings += len(chunk)

    merged = chunk.merge(
        C,
        left_on="movieId",
        right_index=True,
        how="inner"
    )

    # Pondération des genres par les évaluations
    merged[genres] = merged[genres].mul(
        merged["rating"],
        axis=0
    )

    partial = merged.groupby("userId")[genres].sum()

    if profiles is None:
        profiles = partial
    else:
        profiles = profiles.add(
            partial,
            fill_value=0
        )

    print(
        f"Bloc {i:02d} | "
        f"Évaluations traitées : {total_ratings:,}"
    )


# ---------------------------------------------------------
# 3. Matrice P brute
# ---------------------------------------------------------

profiles = profiles.sort_index()

profiles.to_csv(
    DATA / "matrice_P_brute.csv"
)

print("\nDimensions de P :", profiles.shape)


# ---------------------------------------------------------
# 4. Normalisation L2
# ---------------------------------------------------------

P_normalized = normalize(
    profiles.to_numpy(dtype=np.float64),
    norm="l2",
    axis=1
)

P = pd.DataFrame(
    P_normalized,
    index=profiles.index,
    columns=genres
)

P.index.name = "userId"

P.to_csv(
    DATA / "matrice_P.csv"
)


# ---------------------------------------------------------
# 5. Vérifications
# ---------------------------------------------------------

norms = np.linalg.norm(
    P_normalized,
    axis=1
)

summary = {
    "utilisateurs": len(P),
    "genres": len(genres),
    "ratings_apprentissage": total_ratings,
    "valeurs_manquantes": int(P.isna().sum().sum()),
    "profils_nuls": int((norms == 0).sum()),
    "norme_moyenne": float(norms.mean()),
    "norme_minimale": float(norms.min()),
    "norme_maximale": float(norms.max())
}

pd.DataFrame([summary]).to_csv(
    TABLES / "user_profiles_summary.csv",
    index=False
)


# ---------------------------------------------------------
# 6. Résultats
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("RÉSUMÉ FINAL")
print("=" * 70)

for key, value in summary.items():
    print(f"{key:25s} : {value}")

print("\nExemple de profils normalisés :")
print(P.head().round(4))

print("\nConstruction des profils terminée.")
