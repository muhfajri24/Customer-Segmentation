"""Stable project configuration shared by pipeline, app, and validation."""
from pathlib import Path
from typing import Final

PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]
RAW_DATA_PATH: Final = PROJECT_ROOT / "data" / "raw" / "mall_customers.csv"
PROCESSED_DIR: Final = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Final = PROJECT_ROOT / "models"
REPORTS_DIR: Final = PROJECT_ROOT / "reports"
METRICS_DIR: Final = REPORTS_DIR / "metrics"
DIAGNOSTICS_DIR: Final = REPORTS_DIR / "diagnostics"
PERSONAS_DIR: Final = REPORTS_DIR / "personas"
FIGURES_DIR: Final = REPORTS_DIR / "figures"
VALIDATION_DIR: Final = REPORTS_DIR / "validation"

RANDOM_STATE: Final = 42
STABILITY_SEEDS: Final = (0, 7, 21, 42, 99)
K_MIN: Final = 2
K_MAX: Final = 12
EXPECTED_COLUMNS: Final = ("customer_id", "gender", "age", "annual_income_k", "spending_score")

SCENARIOS: Final = {
    "classic_marketing_map": {"label": "Classic Marketing Map", "features": ["annual_income_k", "spending_score"], "interpretability": .9, "actionability": .95},
    "lifecycle_persona": {"label": "Lifecycle Persona", "features": ["age", "annual_income_k", "spending_score"], "interpretability": 1., "actionability": 1.},
    "gender_diagnostic": {"label": "Gender Diagnostic", "features": ["age", "annual_income_k", "spending_score", "gender_encoded"], "interpretability": .6, "actionability": .55},
}

ARTIFACT_PATHS: Final = {
    "clean": PROCESSED_DIR / "customer_segmentation_cleaned.csv",
    "segmented": PROCESSED_DIR / "customer_segments_labeled.csv",
    "comparison": METRICS_DIR / "scenario_cluster_comparison.csv",
    "stability": METRICS_DIR / "cluster_stability.csv",
    "ranking": METRICS_DIR / "segment_design_ranking.csv",
    "gender": DIAGNOSTICS_DIR / "gender_cluster_diagnostic.csv",
    "profiles": PERSONAS_DIR / "persona_profiles.csv",
    "playbook": PERSONAS_DIR / "marketing_playbook.csv",
    "metadata": MODELS_DIR / "final_segment_metadata.json",
    "model": MODELS_DIR / "final_segment_model.joblib",
    "scaler": MODELS_DIR / "final_segment_scaler.joblib",
}
