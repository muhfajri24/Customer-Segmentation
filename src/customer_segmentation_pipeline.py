from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import joblib
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
POWERBI_DIR = PROJECT_ROOT / "powerbi"

DATASET_SLUG = "vjchoudhary7/customer-segmentation-tutorial-in-python"
K_RANGE = range(2, 9)
RANDOM_STATE = 42


def ensure_directories() -> None:
    """Create the project directory structure if it does not already exist."""
    for folder in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, POWERBI_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def download_dataset() -> Path:
    """Download the Kaggle dataset and copy the main CSV into the project."""
    dataset_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    csv_candidates = sorted(dataset_path.rglob("*.csv"))

    if not csv_candidates:
        raise FileNotFoundError(f"No CSV file was found inside {dataset_path}")

    source_path = csv_candidates[0]
    destination = DATA_RAW_DIR / "mall_customers.csv"
    shutil.copy2(source_path, destination)
    return destination


def load_customer_data() -> pd.DataFrame:
    """Load the staged customer dataset from the local raw-data folder."""
    return pd.read_csv(DATA_RAW_DIR / "mall_customers.csv")


def clean_customer_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize the dataset into a modeling-friendly customer table."""
    cleaned = df.copy()
    cleaned.columns = [column.strip() for column in cleaned.columns]
    cleaned = cleaned.rename(
        columns={
            "CustomerID": "customer_id",
            "Gender": "gender",
            "Age": "age",
            "Annual Income (k$)": "annual_income_k",
            "Spending Score (1-100)": "spending_score",
        }
    )

    expected_columns = {"customer_id", "gender", "age", "annual_income_k", "spending_score"}
    missing_columns = expected_columns.difference(cleaned.columns)
    if missing_columns:
        raise ValueError(f"Missing expected columns: {sorted(missing_columns)}")

    cleaned["gender"] = cleaned["gender"].astype(str).str.strip().str.title()
    cleaned["gender_encoded"] = cleaned["gender"].map({"Female": 0, "Male": 1}).fillna(-1).astype(int)

    numeric_columns = ["customer_id", "age", "annual_income_k", "spending_score"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=["age", "annual_income_k", "spending_score"]).drop_duplicates().reset_index(drop=True)
    cleaned.to_csv(DATA_PROCESSED_DIR / "customer_segmentation_cleaned.csv", index=False)
    return cleaned


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler, np.ndarray]:
    """Select clustering features and standardize them."""
    feature_columns = ["age", "annual_income_k", "spending_score", "gender_encoded"]
    features = df[feature_columns].copy()

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    joblib.dump(scaler, MODELS_DIR / "feature_scaler.joblib")
    return features, scaler, scaled_features


def evaluate_cluster_counts(scaled_features: np.ndarray) -> pd.DataFrame:
    """Compare several K values with inertia and clustering quality metrics."""
    records: list[dict[str, float]] = []

    for cluster_count in K_RANGE:
        model = KMeans(n_clusters=cluster_count, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(scaled_features)
        records.append(
            {
                "cluster_count": cluster_count,
                "inertia": float(model.inertia_),
                "silhouette_score": float(silhouette_score(scaled_features, labels)),
                "calinski_harabasz_score": float(calinski_harabasz_score(scaled_features, labels)),
            }
        )

    metrics_df = pd.DataFrame(records).sort_values("cluster_count").reset_index(drop=True)
    metrics_df.to_csv(REPORTS_DIR / "metrics_summary.csv", index=False)
    return metrics_df


def fit_best_kmeans(scaled_features: np.ndarray, metrics_df: pd.DataFrame) -> tuple[KMeans, np.ndarray, int]:
    """Train the final K-Means model using the best silhouette score."""
    best_row = metrics_df.sort_values(
        by=["silhouette_score", "calinski_harabasz_score"],
        ascending=[False, False],
    ).iloc[0]
    best_k = int(best_row["cluster_count"])

    model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20)
    labels = model.fit_predict(scaled_features)
    joblib.dump(model, MODELS_DIR / "kmeans_model.joblib")
    return model, labels, best_k


def fit_pca_projection(scaled_features: np.ndarray) -> tuple[PCA, np.ndarray]:
    """Project the standardized customer space into 2D for visualization."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    projection = pca.fit_transform(scaled_features)
    joblib.dump(pca, MODELS_DIR / "pca_model.joblib")
    return pca, projection


def assign_segment_names(profile_df: pd.DataFrame) -> pd.DataFrame:
    """Create business-friendly segment names from cluster profile patterns."""
    enriched = profile_df.copy()
    income_q1, income_q2 = enriched["annual_income_k_mean"].quantile([0.33, 0.66])
    spend_q1, spend_q2 = enriched["spending_score_mean"].quantile([0.33, 0.66])
    age_q1, age_q2 = enriched["age_mean"].quantile([0.33, 0.66])

    def income_band(value: float) -> str:
        if value <= income_q1:
            return "Mid-Income"
        if value >= income_q2:
            return "Affluent"
        return "Mainstream"

    def spending_band(value: float) -> str:
        if value <= spend_q1:
            return "Low-Spend"
        if value >= spend_q2:
            return "High-Spend"
        return "Balanced-Spend"

    def age_band(value: float) -> str:
        if value <= age_q1:
            return "Young"
        if value >= age_q2:
            return "Mature"
        return "Adult"

    def gender_band(value: float) -> str:
        return "Women" if value >= 0.5 else "Men"

    enriched["segment_name"] = enriched.apply(
        lambda row: f"{age_band(row['age_mean'])} {income_band(row['annual_income_k_mean'])} {spending_band(row['spending_score_mean'])} {gender_band(row['female_share'])}",
        axis=1,
    )
    return enriched


def build_cluster_profiles(segmented_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each customer cluster with descriptive statistics."""
    profile_df = (
        segmented_df.groupby("cluster", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            female_share=("gender_encoded", lambda values: float((values == 0).mean())),
            age_mean=("age", "mean"),
            annual_income_k_mean=("annual_income_k", "mean"),
            spending_score_mean=("spending_score", "mean"),
            age_median=("age", "median"),
            annual_income_k_median=("annual_income_k", "median"),
            spending_score_median=("spending_score", "median"),
        )
        .sort_values("cluster")
        .reset_index(drop=True)
    )
    profile_df["customer_share"] = profile_df["customer_count"] / profile_df["customer_count"].sum()
    profile_df = assign_segment_names(profile_df)
    profile_df.to_csv(REPORTS_DIR / "cluster_profile_summary.csv", index=False)
    return profile_df


def build_segmented_dataset(df: pd.DataFrame, labels: np.ndarray, projection: np.ndarray, profile_df: pd.DataFrame) -> pd.DataFrame:
    """Attach cluster assignments and PCA coordinates to each customer row."""
    segmented = df.copy()
    segmented["cluster"] = labels
    segmented["pca_1"] = projection[:, 0]
    segmented["pca_2"] = projection[:, 1]
    segmented = segmented.merge(profile_df[["cluster", "segment_name"]], on="cluster", how="left")
    segmented.to_csv(DATA_PROCESSED_DIR / "customer_segments_labeled.csv", index=False)
    return segmented


def save_visualizations(segmented_df: pd.DataFrame, metrics_df: pd.DataFrame, profile_df: pd.DataFrame, pca: PCA) -> None:
    """Create charts that are easy to explain in README files and demos."""
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(segmented_df["annual_income_k"], bins=20, kde=True, color="#4c78a8")
    plt.title("Annual Income Distribution")
    plt.xlabel("Annual Income (k$)")

    plt.subplot(1, 2, 2)
    sns.histplot(segmented_df["spending_score"], bins=20, kde=True, color="#f58518")
    plt.title("Spending Score Distribution")
    plt.xlabel("Spending Score")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_distributions.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(metrics_df["cluster_count"], metrics_df["inertia"], marker="o", linewidth=2, color="#54a24b")
    plt.title("Elbow Curve for K-Means")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "elbow_curve.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(metrics_df["cluster_count"], metrics_df["silhouette_score"], marker="o", linewidth=2, color="#e45756")
    plt.title("Silhouette Score by Cluster Count")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "silhouette_scores.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=segmented_df,
        x="annual_income_k",
        y="spending_score",
        hue="segment_name",
        palette="tab10",
        s=70,
    )
    plt.title("Customer Segments by Income and Spending")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "income_spending_clusters.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=segmented_df,
        x="pca_1",
        y="pca_2",
        hue="segment_name",
        palette="tab10",
        s=70,
    )
    plt.title("PCA Projection of Customer Clusters")
    plt.xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    plt.ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pca_cluster_visualization.png", dpi=180)
    plt.close()

    profile_for_plot = profile_df.sort_values("spending_score_mean", ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=profile_for_plot, x="segment_name", y="customer_count", hue="segment_name", palette="Set2", legend=False)
    plt.title("Cluster Size by Segment")
    plt.xlabel("Segment")
    plt.ylabel("Customer Count")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "segment_sizes.png", dpi=180)
    plt.close()


def write_business_summary(profile_df: pd.DataFrame, metrics_df: pd.DataFrame, pca: PCA) -> None:
    """Write a concise business-oriented interpretation of the clustering result."""
    best_row = metrics_df.sort_values(
        by=["silhouette_score", "calinski_harabasz_score"],
        ascending=[False, False],
    ).iloc[0]
    top_segment = profile_df.sort_values("spending_score_mean", ascending=False).iloc[0]
    cautious_segment = profile_df.sort_values("spending_score_mean", ascending=True).iloc[0]

    summary_text = f"""# Customer Segmentation Business Summary

## Segmentation Goal

Group customers based on behavioral similarity so the business can tailor promotions, retention strategy, and merchandising decisions for each segment.

## Best Cluster Configuration

- Selected clusters: `{int(best_row["cluster_count"])}`
- Selection rule: highest `silhouette_score`
- Silhouette score: `{best_row["silhouette_score"]:.4f}`
- Calinski-Harabasz score: `{best_row["calinski_harabasz_score"]:.2f}`
- PCA explained variance: `{(pca.explained_variance_ratio_.sum() * 100):.2f}%`

Cluster comparison:

{metrics_df.to_markdown(index=False)}

## Segment Snapshot

{profile_df[["cluster", "segment_name", "customer_count", "customer_share", "age_mean", "annual_income_k_mean", "spending_score_mean"]].to_markdown(index=False)}

## Key Business Insights

1. `{top_segment["segment_name"]}` has the highest average spending score, making it a strong target for premium bundles, loyalty perks, and VIP-style communication.
2. `{cautious_segment["segment_name"]}` spends the least on average, so activation campaigns should focus on personalized offers, low-risk upsell items, and message testing.
3. Customer segmentation helps marketing avoid one-size-fits-all campaigns because each group shows a different mix of age, income, and spending intensity.

## Recommended Demo Narrative

1. Start with the customer distribution and explain the business goal.
2. Show the elbow and silhouette charts to justify the chosen number of clusters.
3. Open the PCA cluster visualization to show how the customer groups separate.
4. Review `reports/cluster_profile_summary.csv` to explain each segment in business language.
5. Close with what actions the business should take for the highest-value and lowest-engagement segments.
"""

    (REPORTS_DIR / "business_summary.md").write_text(summary_text, encoding="utf-8")


def build_powerbi_outputs(segmented_df: pd.DataFrame, profile_df: pd.DataFrame) -> None:
    """Export flat files that are easy to import into Power BI."""
    dashboard_df = segmented_df.copy()
    dashboard_df["gender_label"] = dashboard_df["gender"].fillna("Unknown")
    dashboard_df["income_band"] = pd.cut(
        dashboard_df["annual_income_k"],
        bins=[-np.inf, 40, 70, np.inf],
        labels=["Low Income", "Middle Income", "High Income"],
    )
    dashboard_df["spending_band"] = pd.cut(
        dashboard_df["spending_score"],
        bins=[-np.inf, 33, 66, np.inf],
        labels=["Low Spend", "Medium Spend", "High Spend"],
    )
    dashboard_df["age_band"] = pd.cut(
        dashboard_df["age"],
        bins=[0, 25, 40, 60, np.inf],
        labels=["18-25", "26-40", "41-60", "60+"],
        include_lowest=True,
    )
    dashboard_df.to_csv(POWERBI_DIR / "customer_segmentation_dashboard.csv", index=False)

    summary_by_segment = profile_df[
        [
            "cluster",
            "segment_name",
            "customer_count",
            "customer_share",
            "female_share",
            "age_mean",
            "annual_income_k_mean",
            "spending_score_mean",
        ]
    ].copy()
    summary_by_segment.to_csv(POWERBI_DIR / "summary_by_segment.csv", index=False)

    summary_by_gender = (
        dashboard_df.groupby("gender_label", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            average_income_k=("annual_income_k", "mean"),
            average_spending_score=("spending_score", "mean"),
        )
    )
    summary_by_gender.to_csv(POWERBI_DIR / "summary_by_gender.csv", index=False)

    summary_by_income_band = (
        dashboard_df.groupby("income_band", as_index=False, observed=False)
        .agg(
            customer_count=("customer_id", "count"),
            average_age=("age", "mean"),
            average_spending_score=("spending_score", "mean"),
        )
    )
    summary_by_income_band.to_csv(POWERBI_DIR / "summary_by_income_band.csv", index=False)

    summary_by_age_band = (
        dashboard_df.groupby("age_band", as_index=False, observed=False)
        .agg(
            customer_count=("customer_id", "count"),
            average_income_k=("annual_income_k", "mean"),
            average_spending_score=("spending_score", "mean"),
        )
    )
    summary_by_age_band.to_csv(POWERBI_DIR / "summary_by_age_band.csv", index=False)


def save_project_metadata(dataset_path: Path, best_k: int, metrics_df: pd.DataFrame, profile_df: pd.DataFrame, pca: PCA) -> None:
    """Store a compact JSON summary for quick inspection."""
    metadata = {
        "dataset": DATASET_SLUG,
        "source_csv": str(dataset_path),
        "best_cluster_count": best_k,
        "pca_explained_variance_ratio": [float(value) for value in pca.explained_variance_ratio_],
        "cluster_metrics": metrics_df.to_dict(orient="records"),
        "segments": profile_df[["cluster", "segment_name", "customer_count", "customer_share"]].to_dict(orient="records"),
    }
    (REPORTS_DIR / "project_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_pipeline() -> dict[str, str]:
    """Run the full customer segmentation workflow from download to reporting."""
    ensure_directories()
    dataset_path = download_dataset()
    raw_df = load_customer_data()
    cleaned_df = clean_customer_data(raw_df)
    _, _, scaled_features = build_feature_matrix(cleaned_df)
    metrics_df = evaluate_cluster_counts(scaled_features)
    kmeans_model, labels, best_k = fit_best_kmeans(scaled_features, metrics_df)
    pca_model, projection = fit_pca_projection(scaled_features)

    temp_segmented = cleaned_df.copy()
    temp_segmented["cluster"] = labels
    profile_df = build_cluster_profiles(temp_segmented)
    segmented_df = build_segmented_dataset(cleaned_df, labels, projection, profile_df)

    save_visualizations(segmented_df, metrics_df, profile_df, pca_model)
    write_business_summary(profile_df, metrics_df, pca_model)
    build_powerbi_outputs(segmented_df, profile_df)
    save_project_metadata(dataset_path, best_k, metrics_df, profile_df, pca_model)

    print("Customer segmentation pipeline completed successfully.")
    print(f"Best cluster count: {best_k}")
    print(f"Cluster output: {DATA_PROCESSED_DIR / 'customer_segments_labeled.csv'}")

    return {
        "dataset_csv": str(dataset_path),
        "best_cluster_count": str(best_k),
        "cluster_output": str(DATA_PROCESSED_DIR / "customer_segments_labeled.csv"),
        "model_path": str(MODELS_DIR / "kmeans_model.joblib"),
        "trained_model_clusters": str(kmeans_model.n_clusters),
    }
