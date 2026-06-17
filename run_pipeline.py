"""
Entry point for the Customer Segmentation project.

The file stays intentionally small so the execution flow is easy to explain:
1. Download and stage the dataset.
2. Clean the customer table.
3. Build customer clusters with K-Means.
4. Export figures, cluster profiles, and business insights.
"""

from src.customer_segmentation_pipeline import run_pipeline


if __name__ == "__main__":
    run_pipeline()
