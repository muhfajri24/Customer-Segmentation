# Segment Selection

## Decision framework

Candidate selection balances mathematical quality with design usefulness. Normalized metric components cover silhouette, Calinski–Harabasz, inverse Davies–Bouldin, stability, minimum cluster share, cluster-size variation, and silhouette variability. Scenario-level interpretability and actionability judgements are explicit inputs, not statistical facts.

## Recommended scenario and K

Classic Marketing Map with K=5 ranked first. Its final metrics are:

- silhouette: 0.554657;
- Calinski–Harabasz: 248.649;
- Davies–Bouldin: 0.572236;
- mean and minimum stability ARI: 1.000;
- minimum cluster share: 11%;
- cluster-size coefficient of variation: 0.539.

The five clusters translate into distinct income–spending profiles while remaining reproducible across the tested seeds.

## Why mathematical strength is insufficient

More features or a larger K can improve a metric while fragmenting the audience or allowing one feature to dominate. The Gender Diagnostic demonstrates this risk: its ranked K=10 candidate produced 9 gender-pure clusters and Cramér's V of 0.991. That result is mathematically structured but less useful as a general default marketing design.

The final candidate is therefore a documented recommendation for this dataset and purpose—not an objectively or universally optimal clustering.
