from pathlib import Path
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "dataTp2.csv"

print("=" * 70)
print("IFT799 - TP2 : EXPLORATION INITIALE")
print("=" * 70)


df = pd.read_csv(DATA_FILE)

print("\n1. DIMENSIONS")
print("-" * 70)
print(f"Lignes    : {df.shape[0]}")
print(f"Colonnes  : {df.shape[1]}")

print("\n2. NOMS DES COLONNES")
print("-" * 70)
print(df.columns.tolist())

print("\n3. PREMIÈRES LIGNES")
print("-" * 70)
print(df.head())


first_col = df.columns[0]

print("\n4. PREMIÈRE COLONNE")
print("-" * 70)
print(f"Nom de la colonne : {first_col}")
print(f"Nombre de valeurs uniques : {df[first_col].nunique()}")
print(f"Valeur minimale : {df[first_col].min()}")
print(f"Valeur maximale : {df[first_col].max()}")

counts = df[first_col].value_counts()

print("\nNombre de tweets par personne - résumé :")
print(counts.describe())


print("\n5. VALEURS MANQUANTES")
print("-" * 70)
print(df.isna().sum())


print("\n6. STATISTIQUES DESCRIPTIVES")
print("-" * 70)
print(df.describe())


if "sentiment" in df.columns:
    print("\n7. DISTRIBUTION DES SENTIMENTS")
    print("-" * 70)
    print(df["sentiment"].value_counts().sort_index())


cluster_columns = list(df.columns[1:6])

print("\n8. VARIABLES UTILISÉES POUR LE CLUSTERING")
print("-" * 70)

for col in cluster_columns:
    print(col)

print("\n9. MIN / MAX DES VARIABLES DE CLUSTERING")
print("-" * 70)

for col in cluster_columns:
    print(
        f"{col:25s} min={df[col].min():.4f} "
        f"max={df[col].max():.4f} "
        f"moyenne={df[col].mean():.4f}"
    )

print("\nExploration terminée.")