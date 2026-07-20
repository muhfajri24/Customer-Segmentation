"""Load final artifacts and match a customer to a saved persona."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACT_PATHS, PROJECT_ROOT
from src.exceptions import ArtifactCompatibilityError, ArtifactNotFoundError, InvalidMatcherInputError

ROOT = PROJECT_ROOT


def load_final_artifacts(root: Path | str = ROOT) -> tuple[Any, Any, dict[str, Any]]:
    """Load and cross-check the scaler, clustering model, and metadata."""
    root = Path(root)
    paths = [root / ARTIFACT_PATHS[key].relative_to(PROJECT_ROOT) for key in ("scaler", "model", "metadata")]
    missing = [str(path.relative_to(root)) for path in paths if not path.exists()]
    if missing:
        raise ArtifactNotFoundError("Artefak belum tersedia: " + ", ".join(missing) + ". Jalankan: python run_pipeline.py")

    scaler = joblib.load(paths[0])
    model = joblib.load(paths[1])
    metadata = json.loads(paths[2].read_text(encoding="utf-8"))
    feature_count = len(metadata.get("feature_columns", []))
    if model.n_clusters != metadata.get("selected_k") or scaler.n_features_in_ != feature_count:
        raise ArtifactCompatibilityError("Model, scaler, dan metadata final tidak kompatibel. Jalankan ulang: python run_pipeline.py")
    return scaler, model, metadata


def match_customer(
    age: float,
    annual_income_k: float,
    spending_score: float,
    project_root: Path | str = ROOT,
) -> dict[str, Any]:
    """Match one validated customer to the closest final persona."""
    if not 18 <= age <= 100:
        raise InvalidMatcherInputError("age harus 18-100")
    if not 0 <= annual_income_k <= 1000:
        raise InvalidMatcherInputError("annual_income_k harus 0-1000")
    if not 1 <= spending_score <= 100:
        raise InvalidMatcherInputError("spending_score harus 1-100")

    scaler, model, metadata = load_final_artifacts(project_root)
    values = {"age": age, "annual_income_k": annual_income_k, "spending_score": spending_score}
    features = metadata["feature_columns"]
    if any(feature not in values for feature in features):
        raise ArtifactCompatibilityError("Model final tidak kompatibel dengan matcher default")

    scaled = scaler.transform(pd.DataFrame([[values[feature] for feature in features]], columns=features))
    cluster = int(model.predict(scaled)[0])
    distance = float(np.linalg.norm(scaled[0] - model.cluster_centers_[cluster]))
    profile_path = Path(project_root) / "reports/personas/persona_profiles.csv"
    profile = pd.read_csv(profile_path).set_index("cluster").loc[cluster]
    if distance < 1:
        similarity = "Sangat dekat dengan pusat persona"
    elif distance < 2:
        similarity = "Cukup dekat dengan pusat persona"
    else:
        similarity = "Di tepi persona; interpretasikan hati-hati"

    return {
        "cluster": cluster,
        "persona_name": metadata["persona_mapping"][str(cluster)],
        "distance_to_cluster_center": distance,
        "similarity_interpretation": similarity,
        "persona_description": profile.description,
        "marketing_opportunity": profile.marketing_opportunity,
        "suggested_campaign": profile.recommended_campaign,
        "suggested_channel": profile.recommended_channel,
        "suggested_kpi": profile.suggested_kpi,
    }
