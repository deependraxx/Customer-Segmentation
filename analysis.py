"""Reproducible Customer Segmentation pipeline (K-Means + Logistic Regression)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "Mall_Customers.csv"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path).dropna().copy()
    df["Gender"] = df["Gender"].str.strip()
    return df


def run_kmeans_segmentation(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    features = ["Annual Income (k$)", "Spending Score (1-100)"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    print("=== K-Means Diagnostics (k = 2..8) ===")
    for candidate_k in range(2, 9):
        model = KMeans(n_clusters=candidate_k, random_state=42, n_init=12)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"k={candidate_k}: inertia={model.inertia_:6.2f}  silhouette={sil:.4f}")

    final_model = KMeans(n_clusters=k, random_state=42, n_init=12)
    segmented = df.copy()
    segmented["Segment"] = final_model.fit_predict(X_scaled)

    summary = (
        segmented.groupby("Segment")
        .agg(
            Count=("CustomerID", "count"),
            Avg_Age=("Age", "mean"),
            Avg_Income=("Annual Income (k$)", "mean"),
            Avg_Score=("Spending Score (1-100)", "mean"),
        )
        .round(2)
    )
    print(f"\n=== Segment Profiles (k = {k}) ===")
    print(summary.to_string())
    return segmented


def run_logistic_baseline(df: pd.DataFrame) -> None:
    """Leak-free baseline classifying above-average Spending Score."""
    model_df = df.copy()
    model_df["Gender_Encoded"] = model_df["Gender"].map({"Male": 0, "Female": 1})

    X = model_df[["Age", "Annual Income (k$)", "Gender_Encoded"]]
    y_raw = model_df["Spending Score (1-100)"]

    # Split BEFORE scaling or thresholding to avoid data leakage.
    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y_raw, test_size=0.2, random_state=42
    )
    threshold = y_train_raw.mean()
    y_train = (y_train_raw > threshold).astype(int)
    y_test = (y_test_raw > threshold).astype(int)

    pipeline = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\n=== Logistic Regression Baseline (Above-Average Spend) ===")
    print(f"Train-set threshold: {threshold:.2f}")
    print(f"Test accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=["Low", "High"]))


def main() -> None:
    df = load_data()
    segmented = run_kmeans_segmentation(df, k=5)
    run_logistic_baseline(df)
    output_path = Path(__file__).resolve().parent / "segmented_customers.csv"
    segmented.to_csv(output_path, index=False)
    print(f"\nSaved segmented output to {output_path.name}")


if __name__ == "__main__":
    main()
