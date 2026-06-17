# %%
"""
Notebook-style walkthrough for the Customer Segmentation project.

Open this file in VS Code and run it cell by cell for a demo flow that feels
similar to Google Colab.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.customer_segmentation_pipeline import (  # noqa: E402
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    build_powerbi_outputs,
    build_cluster_profiles,
    build_feature_matrix,
    build_segmented_dataset,
    clean_customer_data,
    download_dataset,
    ensure_directories,
    evaluate_cluster_counts,
    fit_best_kmeans,
    fit_pca_projection,
    load_customer_data,
    save_visualizations,
    write_business_summary,
)


sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def show_section(title: str, subtitle: str = "") -> None:
    """Display a section heading for easier presentation."""
    text = f"## {title}"
    if subtitle:
        text += f"\n\n{subtitle}"
    display(Markdown(text))


# %%
show_section("1. Dataset Download", "Download the Mall Customers dataset and prepare the project folders.")
ensure_directories()
dataset_csv = download_dataset()
print("Dataset CSV:", dataset_csv)


# %%
show_section("2. Load the Raw Table", "Read the original customer table before cleaning or clustering.")
raw_df = load_customer_data()
print("Raw shape:", raw_df.shape)
display(raw_df.head())


# %%
show_section("3. Clean the Dataset", "Rename columns, convert types, and create the encoded gender feature.")
cleaned_df = clean_customer_data(raw_df)
print("Cleaned shape:", cleaned_df.shape)
display(cleaned_df.head())


# %%
show_section("4. Quick Feature Review", "Check the main behavioral variables used by K-Means.")
display(cleaned_df[["age", "annual_income_k", "spending_score"]].describe().T)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(cleaned_df["annual_income_k"], bins=20, kde=True, color="#4c78a8")
plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (k$)")

plt.subplot(1, 2, 2)
sns.histplot(cleaned_df["spending_score"], bins=20, kde=True, color="#f58518")
plt.title("Spending Score Distribution")
plt.xlabel("Spending Score")
plt.tight_layout()
plt.show()


# %%
show_section("5. Standardize Clustering Features", "Scale age, income, spending, and gender before clustering.")
feature_df, scaler, scaled_features = build_feature_matrix(cleaned_df)
display(feature_df.head())
print("Scaled feature matrix shape:", scaled_features.shape)
print("Scaler mean:", scaler.mean_)


# %%
show_section("6. Compare Candidate Cluster Counts", "Use inertia and silhouette score to pick a reasonable K.")
metrics_df = evaluate_cluster_counts(scaled_features)
display(metrics_df)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(metrics_df["cluster_count"], metrics_df["inertia"], marker="o", linewidth=2, color="#54a24b")
plt.title("Elbow Curve")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")

plt.subplot(1, 2, 2)
plt.plot(metrics_df["cluster_count"], metrics_df["silhouette_score"], marker="o", linewidth=2, color="#e45756")
plt.title("Silhouette Score")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.tight_layout()
plt.show()


# %%
show_section("7. Train the Final K-Means Model", "Pick the best K using silhouette score, then assign customers to clusters.")
kmeans_model, labels, best_k = fit_best_kmeans(scaled_features, metrics_df)
print("Best K:", best_k)
print("Cluster centers shape:", kmeans_model.cluster_centers_.shape)


# %%
show_section("8. PCA Cluster Visualization", "Project the standardized feature space into 2 dimensions for presentation.")
pca_model, projection = fit_pca_projection(scaled_features)
temp_segmented = cleaned_df.copy()
temp_segmented["cluster"] = labels
profile_df = build_cluster_profiles(temp_segmented)
segmented_df = build_segmented_dataset(cleaned_df, labels, projection, profile_df)

display(profile_df)
display(segmented_df.head())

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
plt.xlabel(f"PCA 1 ({pca_model.explained_variance_ratio_[0] * 100:.1f}% variance)")
plt.ylabel(f"PCA 2 ({pca_model.explained_variance_ratio_[1] * 100:.1f}% variance)")
plt.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()


# %%
show_section("9. Income vs Spending Segments", "This is often the easiest chart to explain to non-technical audiences.")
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
plt.show()


# %%
show_section("10. Export Deliverables", "Save charts, CSV outputs, and the business summary for README or portfolio use.")
save_visualizations(segmented_df, metrics_df, profile_df, pca_model)
write_business_summary(profile_df, metrics_df, pca_model)
build_powerbi_outputs(segmented_df, profile_df)

output_files = pd.DataFrame(
    {
        "file_name": [
            "data/processed/customer_segmentation_cleaned.csv",
            "data/processed/customer_segments_labeled.csv",
            "reports/metrics_summary.csv",
            "reports/cluster_profile_summary.csv",
            "reports/business_summary.md",
            "reports/figures/pca_cluster_visualization.png",
            "powerbi/customer_segmentation_dashboard.csv",
        ],
        "description": [
            "Cleaned customer table",
            "Customer data with cluster labels and PCA coordinates",
            "Cluster quality metrics across candidate K values",
            "Business-friendly summary of each cluster",
            "Recommended business interpretation",
            "PCA chart for presentation",
            "Power BI-ready flat dashboard dataset",
        ],
    }
)
display(output_files)
print((REPORTS_DIR / "business_summary.md").read_text(encoding="utf-8"))


# %%
show_section("11. Final Summary", "Wrap up the project with the most important story points.")
print("Analysis completed.")
print("Best K:", best_k)
print("Labeled dataset:", DATA_PROCESSED_DIR / "customer_segments_labeled.csv")
print("PCA figure:", FIGURES_DIR / "pca_cluster_visualization.png")
display(profile_df)
