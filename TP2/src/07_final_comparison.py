from pathlib import Path

import pandas as pd



PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "output" / "tables"



results = pd.DataFrame(
    [
        {
            "Méthode": "K-means baseline",
            "Variables": "5 variables",
            "Accuracy": 0.708033,
            "Precision_macro": 0.753626,
            "Recall_macro": 0.708033,
            "F1_macro": 0.703354,
            "Silhouette": 0.339596,
        },
        {
            "Méthode": "K-means amélioré",
            "Variables": "valence + anger + happiness",
            "Accuracy": 0.723367,
            "Precision_macro": 0.768232,
            "Recall_macro": 0.723367,
            "F1_macro": 0.719899,
            "Silhouette": 0.391181,
        },
        {
            "Méthode": "Spectral Clustering",
            "Variables": "5 variables",
            "Accuracy": 0.643700,
            "Precision_macro": 0.728900,
            "Recall_macro": 0.643700,
            "F1_macro": 0.632300,
            "Silhouette": 0.346900,
        },
    ]
)



results = results.sort_values(
    by="F1_macro",
    ascending=False,
).reset_index(drop=True)

results.insert(
    0,
    "Rang",
    range(1, len(results) + 1),
)



print("=" * 90)
print("IFT799 - TP2 : COMPARAISON FINALE DES MÉTHODES")
print("=" * 90)

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)



output_file = TABLES_DIR / "final_method_comparison.csv"

results.to_csv(
    output_file,
    index=False,
)

print("\nRésultats sauvegardés dans :")
print(output_file)