# Methodology

## Data validation and preprocessing

The pipeline normalizes the original Mall Customers column names and validates required fields, numeric conversion, missing values, duplicate IDs, duplicate rows, gender categories, and plausible numeric ranges. Customer ID remains an identifier and is explicitly excluded from every feature scenario.

## Scaling and feature scenarios

Each scenario receives its own `StandardScaler`, fitted only to its declared feature columns:

- Classic Marketing Map: annual income and spending score.
- Lifecycle Persona: age, annual income, and spending score.
- Gender Diagnostic: age, annual income, spending score, and encoded gender.

Standardization gives each included feature unit variance. This makes comparison fairer across measurement units, but also means a binary feature can materially affect Euclidean distance; that is why gender is evaluated diagnostically.

## K-Means experiment

For every scenario, K=2–12 is fitted with K-Means using `n_init=20`. The reference evaluation and final model use random state 42. K-Means minimizes within-cluster squared Euclidean distance and works best when clusters are reasonably compact in the selected feature space.

## Evaluation metrics

- Inertia measures within-cluster squared distance; lower values naturally follow larger K.
- Silhouette compares within-cluster cohesion with nearest-cluster separation; higher is better.
- Calinski–Harabasz rewards compact clusters with strong between-cluster separation; higher is better.
- Davies–Bouldin compares cluster spread with separation; lower is better.
- Minimum cluster share and size coefficient of variation capture operational balance.

No single metric determines the recommendation.

## Stability testing

Every scenario/K combination is refitted with seeds 0, 7, 21, 42, and 99. Pairwise Adjusted Rand Index compares assignment agreement. The pipeline records mean and minimum ARI plus silhouette variability.

## Persona profiling

The final labels are summarized using customer count/share; age, income, and spending means/medians; gender distribution for profiling only; and distance from overall means. Deterministic rules map those observed patterns to concise unique persona names. Marketing actions remain explicitly testable hypotheses.

## Reproducibility and validation

`python run_pipeline.py` rebuilds metrics, diagnostics, personas, models, figures, and validation reports. `python -m src.artifact_validation` checks cross-artifact consistency and fails on critical disagreement.
