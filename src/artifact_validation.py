import json
import re
from pathlib import Path

import joblib
import pandas as pd

from src.config import ARTIFACT_PATHS, PROJECT_ROOT, VALIDATION_DIR

FORBIDDEN_BEHAVIOR = ("loyal customer", "frequent buyer", "high retention", "preferred product", "lifetime value", "churn risk")

def _write_text_if_changed(path, content):
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")

def validate_artifacts(root=None, write_reports=True, fail_on_error=True):
    root = Path(root or PROJECT_ROOT)
    paths = {name: root / ARTIFACT_PATHS[key].relative_to(PROJECT_ROOT) for name, key in {"comparison": "comparison", "stability": "stability", "ranking": "ranking", "metadata": "metadata", "model": "model", "scaler": "scaler", "profiles": "profiles", "playbook": "playbook", "customers": "segmented"}.items()}
    checks, errors = [], []
    def check(name, condition, detail):
        checks.append({"name": name, "status": "pass" if condition else "fail", "detail": detail})
        if not condition: errors.append(f"{name}: {detail}")
    missing = [str(p.relative_to(root)) for p in paths.values() if not p.exists()]
    check("required_artifacts", not missing, f"missing={missing}")
    if missing:
        result = {"status": "failed", "critical_errors": errors, "checks": checks}
    else:
        comparison, stability, ranking = pd.read_csv(paths["comparison"]), pd.read_csv(paths["stability"]), pd.read_csv(paths["ranking"])
        profiles, playbook, customers = pd.read_csv(paths["profiles"]), pd.read_csv(paths["playbook"]), pd.read_csv(paths["customers"])
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8")); model, scaler = joblib.load(paths["model"]), joblib.load(paths["scaler"])
        sid, k = metadata["selected_scenario"]["id"], int(metadata["selected_k"])
        check("selected_candidate_exists", len(comparison.query("scenario_id == @sid and cluster_count == @k")) == 1, f"scenario={sid}, K={k}")
        check("stability_candidate_exists", len(stability.query("scenario_id == @sid and cluster_count == @k")) == 1, f"scenario={sid}, K={k}")
        check("model_k_matches", model.n_clusters == k, f"model={model.n_clusters}, metadata={k}")
        check("scaler_features_match", scaler.n_features_in_ == len(metadata["feature_columns"]), f"scaler={scaler.n_features_in_}, metadata={len(metadata['feature_columns'])}")
        check("customer_id_excluded", "customer_id" not in comparison.feature_columns.str.split("|").explode().tolist(), "customer_id must never cluster")
        check("persona_count_matches_k", len(profiles) == k, f"personas={len(profiles)}, K={k}")
        check("one_persona_per_cluster", profiles.cluster.nunique() == k and profiles.persona_name.is_unique, "clusters/personas must be one-to-one")
        valid_pairs = set(zip(profiles.cluster.astype(int), profiles.persona_name)); customer_pairs = set(zip(customers.cluster.astype(int), customers.persona_name))
        check("customer_assignments_valid", customer_pairs <= valid_pairs and customers.cluster.notna().all() and customers.persona_name.notna().all(), f"invalid_pairs={customer_pairs-valid_pairs}")
        check("customer_share_sum", abs(profiles.customer_share.sum()-1) < 1e-6, f"sum={profiles.customer_share.sum():.12f}")
        check("customer_count_sum", profiles.customer_count.sum() == len(customers), f"profile={profiles.customer_count.sum()}, rows={len(customers)}")
        check("playbook_coverage", set(profiles.persona_name) == set(playbook.persona_name), "every persona needs one playbook row")
        check("marketing_actions_present", playbook.recommended_campaign.fillna("").str.strip().ne("").all(), "campaign hypothesis required")
        check("kpis_present", playbook.suggested_kpi.fillna("").str.strip().ne("").all(), "KPI required")
        combined = " ".join(playbook.astype(str).values.ravel()).lower()
        unsupported = [term for term in FORBIDDEN_BEHAVIOR if term in combined]
        check("unsupported_behavior_absent", not unsupported, f"found={unsupported}")
        output_text = " ".join(p.read_text(encoding="utf-8", errors="ignore") for p in paths.values() if p.suffix in {".csv", ".json"})
        absolute = bool(re.search(r"[A-Za-z]:[\\/]", output_text))
        check("project_relative_outputs", not absolute, "generated text artifacts must not contain absolute Windows paths")
        check("selection_language_responsible", "not objectively optimal" in metadata.get("selection_language", "").lower(), "metadata must avoid optimality claim")
        result = {"status": "passed" if not errors else "failed", "selected_scenario": sid, "selected_k": k, "critical_errors": errors, "checks": checks}
    if write_reports:
        folder = root / VALIDATION_DIR.relative_to(PROJECT_ROOT); folder.mkdir(parents=True, exist_ok=True)
        _write_text_if_changed(folder/"artifact_validation.json", json.dumps(result, indent=2))
        lines = ["# Artifact Validation", "", f"**Status:** {result['status'].upper()}", "", "| Check | Status | Detail |", "|---|---|---|"] + [f"| {c['name']} | {c['status']} | {c['detail']} |" for c in checks]
        _write_text_if_changed(folder/"artifact_validation.md", "\n".join(lines)+"\n")
    if errors and fail_on_error: raise RuntimeError("Artifact validation failed:\n- " + "\n- ".join(errors))
    return result

if __name__ == "__main__":
    print(json.dumps(validate_artifacts(), indent=2))
