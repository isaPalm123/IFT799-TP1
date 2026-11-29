from pathlib import Path

import pandas as pd

from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    precision_recall_fscore_support,
    accuracy_score,
    confusion_matrix,
)

from scipy.optimize import linear_sum_assignment




PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "dataTp2.csv"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"

TABLES_DIR.mkdir(parents=True, exist_ok=True)



df = pd.read_csv(DATA_FILE)

features = [
    "valence_intensity",
    "fear_intensity",
    "anger_intensity",
    "happiness_intensity",
    "sadness_intensity",
]

X = df[features].copy()
y_true = df["sentiment"].to_numpy()



scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



print("=" * 70)
print("IFT799 - TP2 : SPECTRAL CLUSTERING")
print("=" * 70)

print("\nCalcul du clustering spectral...")

model = SpectralClustering(
    n_clusters=3,
    affinity="nearest_neighbors",
    n_neighbors=10,
    assign_labels="kmeans",
    random_state=42,
    n_jobs=-1,
)

clusters = model.fit_predict(X_scaled)

print("Clustering terminé.")



contingency = pd.crosstab(
    df["sentiment"],
    clusters,
    rownames=["Sentiment réel"],
    colnames=["Cluster spectral"],
)

print("\nMatrice de contingence :")
print(contingency)

matrix = contingency.to_numpy()

row_ind, col_ind = linear_sum_assignment(
    -matrix
)

sentiment_values = contingency.index.to_numpy()
cluster_values = contingency.columns.to_numpy()

mapping = {}

for row, col in zip(row_ind, col_ind):
    mapping[cluster_values[col]] = sentiment_values[row]

print("\nCorrespondance cluster -> sentiment :")

for cluster, sentiment in sorted(mapping.items()):
    print(f"Cluster {cluster} -> Sentiment {sentiment}")



y_pred = pd.Series(clusters).map(mapping).to_numpy()



precision, recall, f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels=[-1, 0, 1],
    average="macro",
    zero_division=0,
)

accuracy = accuracy_score(
    y_true,
    y_pred,
)

silhouette = silhouette_score(
    X_scaled,
    clusters,
    sample_size=10000,
    random_state=42,
)



cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[-1, 0, 1],
)

cm_df = pd.DataFrame(
    cm,
    index=["Réel -1", "Réel 0", "Réel 1"],
    columns=["Prédit -1", "Prédit 0", "Prédit 1"],
)



print("\n" + "=" * 70)
print("RÉSULTATS")
print("=" * 70)

print(f"Accuracy        : {accuracy:.4f}")
print(f"Precision macro : {precision:.4f}")
print(f"Recall macro    : {recall:.4f}")
print(f"F1 macro        : {f1:.4f}")
print(f"Silhouette      : {silhouette:.4f}")

print("\nMatrice de confusion :")
print(cm_df)



summary = pd.DataFrame(
    [
        {
            "method": "Spectral Clustering",
            "features": 5,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1,
            "silhouette": silhouette,
        }
    ]
)

summary.to_csv(
    TABLES_DIR / "spectral_clustering_summary.csv",
    index=False,
)

contingency.to_csv(
    TABLES_DIR / "spectral_clustering_contingency.csv"
)

cm_df.to_csv(
    TABLES_DIR / "spectral_clustering_confusion_matrix.csv"
)

print("\nRésultats sauvegardés dans TP2/output/tables/")