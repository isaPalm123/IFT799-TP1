from pathlib import Path
from itertools import combinations

import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    precision_recall_fscore_support,
    accuracy_score,
)

from scipy.optimize import linear_sum_assignment




PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "dataTp2.csv"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"

TABLES_DIR.mkdir(parents=True, exist_ok=True)



df = pd.read_csv(DATA_FILE)

all_features = [
    "valence_intensity",
    "fear_intensity",
    "anger_intensity",
    "happiness_intensity",
    "sadness_intensity",
]

y_true = df["sentiment"].to_numpy()



def evaluate_feature_subset(features):

    X = df[features].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=20,
    )

    clusters = model.fit_predict(X_scaled)


    contingency = pd.crosstab(
        df["sentiment"],
        clusters,
    )

    matrix = contingency.to_numpy()

    row_ind, col_ind = linear_sum_assignment(
        -matrix
    )

    sentiment_values = contingency.index.to_numpy()
    cluster_values = contingency.columns.to_numpy()

    mapping = {}

    for row, col in zip(row_ind, col_ind):
        mapping[cluster_values[col]] = sentiment_values[row]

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

    return {
        "features": ", ".join(features),
        "n_features": len(features),
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "silhouette": silhouette,
    }



feature_sets = []

# Baseline: all five variables
feature_sets.append(all_features)

# All 3-variable combinations
for subset in combinations(all_features, 3):
    feature_sets.append(list(subset))

# All 4-variable combinations
for subset in combinations(all_features, 4):
    feature_sets.append(list(subset))


results = []

print("=" * 80)
print("IFT799 - TP2 : AMÉLIORATION K-MEANS PAR SÉLECTION DE VARIABLES")
print("=" * 80)

for features in feature_sets:

    result = evaluate_feature_subset(features)

    results.append(result)

    print("\nVariables :", result["features"])
    print(f"Accuracy      : {result['accuracy']:.4f}")
    print(f"Precision     : {result['precision_macro']:.4f}")
    print(f"Recall        : {result['recall_macro']:.4f}")
    print(f"F1 macro      : {result['f1_macro']:.4f}")
    print(f"Silhouette    : {result['silhouette']:.4f}")


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_macro",
    ascending=False,
)

output_file = TABLES_DIR / "kmeans_feature_selection.csv"

results_df.to_csv(
    output_file,
    index=False,
)

print("\n" + "=" * 80)
print("MEILLEURES CONFIGURATIONS SELON F1 MACRO")
print("=" * 80)

print(
    results_df[
        [
            "features",
            "n_features",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "silhouette",
        ]
    ]
    .head(10)
    .to_string(index=False)
)

print("\nRésultats sauvegardés dans :")
print(output_file)