import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from src.artifact_validation import validate_artifacts
from src.customer_matcher import load_final_artifacts, match_customer
from src.customer_segmentation_pipeline import (
    SCENARIOS,
    build_personas,
    build_scenario_preview,
    evaluate_scenarios,
    get_scenario_features,
    prepare_features,
    valid_cluster_counts,
    validate_customer_data,
)


@pytest.fixture
def customers():
    rng = np.random.default_rng(3); n = 30
    return pd.DataFrame({"CustomerID": range(1, n+1), "Gender": np.where(np.arange(n)%2, "Male", "Female"), "Age": rng.integers(18, 70, n), "Annual Income (k$)": rng.integers(15, 130, n), "Spending Score (1-100)": rng.integers(1, 101, n)})

def test_required_columns(customers):
    with pytest.raises(ValueError, match="Kolom wajib"): validate_customer_data(customers.drop(columns="Age"))

def test_customer_id_excluded():
    assert all("customer_id" not in get_scenario_features(sid) for sid in SCENARIOS)

def test_scenario_definitions():
    assert get_scenario_features("classic_marketing_map") == ["annual_income_k", "spending_score"]
    assert get_scenario_features("lifecycle_persona") == ["age", "annual_income_k", "spending_score"]
    assert "gender_encoded" in get_scenario_features("gender_diagnostic")
    assert all("gender_encoded" not in get_scenario_features(sid) for sid in SCENARIOS if sid != "gender_diagnostic")

def test_scaler_behavior(customers):
    df = validate_customer_data(customers); _, values = prepare_features(df, "lifecycle_persona"); assert np.allclose(values.mean(axis=0), 0, atol=1e-8)

def test_k_validity():
    assert valid_cluster_counts(8) == [2, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError): valid_cluster_counts(2)

@pytest.mark.integration
def test_cluster_count_and_stability(customers):
    metrics, stability = evaluate_scenarios(validate_customer_data(customers)); assert len(metrics) == 33 and len(stability) == 33; assert stability.mean_stability_ari.between(-1, 1).all()

def test_model_preview_is_deterministic(customers):
    df = validate_customer_data(customers)
    first = build_scenario_preview(df, "classic_marketing_map", 4)
    second = build_scenario_preview(df, "classic_marketing_map", 4)
    assert first.cluster.equals(second.cluster)
    assert first.cluster.nunique() == 4

def test_persona_uniqueness(customers):
    df = validate_customer_data(customers); _, x = prepare_features(df, "lifecycle_persona"); labels = KMeans(3, random_state=42, n_init=10).fit_predict(x); profiles, _ = build_personas(df, labels); assert profiles.persona_name.is_unique

def test_invalid_ranges(customers):
    customers.loc[0, "Age"] = 5
    with pytest.raises(ValueError, match="age"): validate_customer_data(customers)

def test_missing_artifact_handling(tmp_path):
    with pytest.raises(FileNotFoundError, match="python run_pipeline.py"): load_final_artifacts(tmp_path)

def test_matcher_output():
    result = match_customer(35, 60, 55); assert {"cluster", "persona_name", "distance_to_cluster_center", "similarity_interpretation", "persona_description", "marketing_opportunity", "suggested_campaign", "suggested_channel", "suggested_kpi"} <= result.keys()
    profiles = set(pd.read_csv("reports/personas/persona_profiles.csv").persona_name)
    assert result["persona_name"] in profiles

def test_saved_model_loading():
    scaler, model, metadata = load_final_artifacts(); assert hasattr(scaler, "transform") and hasattr(model, "predict") and metadata["selected_k"] == model.n_clusters

def test_metadata_excludes_customer_id():
    metadata = json.loads(Path("models/final_segment_metadata.json").read_text()); assert "customer_id" not in metadata["feature_columns"]

@pytest.mark.integration
def test_artifact_consistency():
    assert validate_artifacts(write_reports=False)["status"] == "passed"

def test_persona_actions_and_shares():
    profiles = pd.read_csv("reports/personas/persona_profiles.csv"); playbook = pd.read_csv("reports/personas/marketing_playbook.csv")
    assert profiles.customer_share.sum() == pytest.approx(1)
    assert profiles.persona_name.is_unique
    assert playbook.recommended_campaign.notna().all() and playbook.suggested_kpi.notna().all()

def test_default_matcher_uses_no_gender():
    _, _, metadata = load_final_artifacts()
    assert "gender_encoded" not in metadata["feature_columns"]

def test_deterministic_persona_mapping(customers):
    df = validate_customer_data(customers); _, values = prepare_features(df, "lifecycle_persona")
    labels = KMeans(3, random_state=42, n_init=10).fit_predict(values)
    first, _ = build_personas(df, labels); second, _ = build_personas(df, labels)
    assert first.set_index("cluster").persona_name.to_dict() == second.set_index("cluster").persona_name.to_dict()

def test_readme_references_exist():
    text = Path("README.md").read_text(encoding="utf-8")
    links = __import__("re").findall(r"\[[^]]+\]\(([^)]+)\)", text)
    assert links and all(Path(link).exists() for link in links if not link.startswith(("http://", "https://")))

def test_generated_text_has_no_absolute_paths():
    text_paths = list(Path("reports").rglob("*.csv")) + list(Path("reports").rglob("*.md")) + [Path("models/final_segment_metadata.json")]
    assert not any(__import__("re").search(r"[A-Za-z]:[\\/]", p.read_text(encoding="utf-8")) for p in text_paths)

def test_generated_output_schemas():
    expected = {
        "reports/metrics/scenario_cluster_comparison.csv": {"scenario_id", "cluster_count", "silhouette_score", "davies_bouldin_score"},
        "reports/metrics/cluster_stability.csv": {"scenario_id", "cluster_count", "mean_stability_ari"},
        "reports/personas/persona_profiles.csv": {"cluster", "persona_name", "customer_count", "customer_share"},
    }
    for path, columns in expected.items(): assert columns <= set(pd.read_csv(path).columns)

def test_streamlit_source_compiles():
    compile(Path("app.py").read_text(encoding="utf-8"), "app.py", "exec")
