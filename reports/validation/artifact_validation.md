# Artifact Validation

**Status:** PASSED

| Check | Status | Detail |
|---|---|---|
| required_artifacts | pass | missing=[] |
| selected_candidate_exists | pass | scenario=classic_marketing_map, K=5 |
| stability_candidate_exists | pass | scenario=classic_marketing_map, K=5 |
| model_k_matches | pass | model=5, metadata=5 |
| scaler_features_match | pass | scaler=2, metadata=2 |
| customer_id_excluded | pass | customer_id must never cluster |
| persona_count_matches_k | pass | personas=5, K=5 |
| one_persona_per_cluster | pass | clusters/personas must be one-to-one |
| customer_assignments_valid | pass | invalid_pairs=set() |
| customer_share_sum | pass | sum=1.000000000000 |
| customer_count_sum | pass | profile=200, rows=200 |
| playbook_coverage | pass | every persona needs one playbook row |
| marketing_actions_present | pass | campaign hypothesis required |
| kpis_present | pass | KPI required |
| unsupported_behavior_absent | pass | found=[] |
| project_relative_outputs | pass | generated text artifacts must not contain absolute Windows paths |
| selection_language_responsible | pass | metadata must avoid optimality claim |
