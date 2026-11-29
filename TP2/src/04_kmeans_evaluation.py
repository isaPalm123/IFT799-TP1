from pathlib import Path

import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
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

y_true = df["sentiment"].copy()



scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



# K-means with K = 3


model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=20,
)

clusters = model.fit_predict(X_scaled)

# Initial contingency matrix

contingency = pd.crosstab(
    y_true,
    clusters,
    rownames=["Sentiment réel"],
    colnames=["Cluster K-means"],
)

print("=" * 70)
print("IFT799 - TP2 : ÉVALUATION K-MEANS K=3")
print("=" * 70)

print("\nMatrice de contingence initiale :")
print(contingency)


# Optimal cluster-label mapping
# Hungarian algorithm

matrix = contingency.to_numpy()

row_ind, col_ind = linear_sum_assignment(
    -matrix
)

sentiment_values = contingency.index.to_numpy()
cluster_values = contingency.columns.to_numpy()

mapping = {}

for row, col in zip(row_ind, col_ind):
    mapping[cluster_values[col]] = sentiment_values[row]


print("\nCorrespondance optimale cluster -> sentiment :")

for cluster, sentiment in sorted(mapping.items()):
    print(f"Cluster {cluster} -> Sentiment {sentiment}")


# Convert clusters to predicted sentiment

y_pred = pd.Series(clusters).map(mapping).to_numpy()


# Confusion matrix after mapping

labels = [-1, 0, 1]

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=labels,
)

cm_df = pd.DataFrame(
    cm,
    index=["Réel -1", "Réel 0", "Réel 1"],
    columns=["Prédit -1", "Prédit 0", "Prédit 1"],
)

print("\nMatrice de confusion après correspondance :")
print(cm_df)


# Classification metrics

report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=[
        "Négatif",
        "Neutre",
        "Positif",
    ],
    output_dict=True,
)

report_df = pd.DataFrame(report).transpose()

print("\nRapport de classification :")
print(report_df)

accuracy = accuracy_score(
    y_true,
    y_pred,
)

print(f"\nAccuracy globale : {accuracy:.4f}")

# Save outputs

contingency.to_csv(
    TABLES_DIR / "kmeans_k3_contingency.csv"
)

cm_df.to_csv(
    TABLES_DIR / "kmeans_k3_confusion_matrix.csv"
)

report_df.to_csv(
    TABLES_DIR / "kmeans_k3_classification_report.csv"
)

results_df = df.copy()
results_df["cluster_kmeans"] = clusters
results_df["sentiment_pred"] = y_pred

results_df.to_csv(
    TABLES_DIR / "kmeans_k3_assignments.csv",
    index=False,
)

print("\nRésultats sauvegardés dans TP2/output/tables/")