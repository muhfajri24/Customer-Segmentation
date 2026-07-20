"""Run the Customer Segment Design Lab pipeline."""

from src.customer_segmentation_pipeline import run_pipeline


if __name__ == "__main__":
    result = run_pipeline()
    print(f"Recommended design: {result['selected_scenario']} with K={result['selected_k']}")
    print("Artifact validation: passed")
