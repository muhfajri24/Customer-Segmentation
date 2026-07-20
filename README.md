# Customer Segment Design Lab

*Exploring how feature selection shapes customer personas and marketing strategy*

Customer segmentation is not only about maximizing a clustering score. Different feature sets and cluster counts can produce mathematically different—but operationally unequal—customer groups. This project compares three segment designs and recommends one by balancing separation, stability, cluster size, interpretability, actionability, and responsible feature selection.

## The Segment Design Question

The experiment asks: **How do feature selection and K change the quality, interpretability, and marketing usefulness of customer segments?**

The highest mathematical score is useful evidence, but it is not automatically the most useful marketing design. A candidate can separate observations cleanly while producing tiny, unstable, or feature-dominated clusters that are harder to act on responsibly.

## Dataset Scope

The validated dataset contains **200 mall customer profiles** with customer ID, gender, age, annual income in thousands of dollars, and a supplied spending score from 1–100. It comes from the public Kaggle dataset `vjchoudhary7/customer-segmentation-tutorial-in-python`.

The spending score is a provided index with limited contextual definition. The data does **not** contain transactions, recency, purchase frequency, campaign response, product preference, lifetime value, or observed customer value. Customer ID is validated but never used as a clustering feature. Gender is retained for diagnostic and descriptive profiling, not final default inference.

## Three Segment Designs

| Design | Features | Purpose | Best design-level finding |
|---|---|---|---|
| Classic Marketing Map | Annual income, spending score | Produce a compact, campaign-friendly map | K=5 was stable across all tested seeds and ranked first overall |
| Lifecycle Persona | Age, annual income, spending score | Add lifecycle context to profiles | Added interpretive context, but lower separation than the final design |
| Gender Diagnostic | Age, annual income, spending score, gender | Test whether gender dominates segment identity | At its ranked candidate, 9 of 10 clusters were gender-pure |

All scenarios are evaluated for K=2–12 with inertia, silhouette, Calinski–Harabasz, Davies–Bouldin, cluster-size balance, and stability across five random seeds. Full results are in [scenario_cluster_comparison.csv](reports/metrics/scenario_cluster_comparison.csv) and [cluster_stability.csv](reports/metrics/cluster_stability.csv).

## When an Extra Feature Produced a Worse Design

Adding gender did not improve the K=5 silhouette result: Gender Diagnostic scored **0.314**, compared with **0.417** for Lifecycle Persona and **0.555** for Classic Marketing Map. Its ranked K=10 candidate produced 9 gender-pure clusters, gender–cluster Cramér's V of **0.991**, and mean gender entropy of **0.037 bits**.

This is a feature-dominance and segmentation-design finding—not a broad fairness claim. Gender accounted for about **23.9%** of average pairwise squared distance in the four-feature diagnostic space and made cluster identity less generally useful for default marketing inference.

![Gender dominance comparison](reports/figures/gender_dominance_comparison.png)

## How the Final Design Was Selected

The ranking combines:

- silhouette and Calinski–Harabasz scores;
- inverse Davies–Bouldin score;
- mean and minimum stability;
- minimum cluster share and cluster-size balance;
- documented interpretability and actionability judgement.

The recommended design is **Classic Marketing Map with K=5**. It achieved silhouette **0.555**, Calinski–Harabasz **248.65**, Davies–Bouldin **0.572**, mean/minimum stability ARI **1.000**, and an 11% minimum cluster share. This is a recommendation under a documented decision framework, not a universally optimal model.

![Scenario comparison](reports/figures/feature_scenario_comparison.png)

## Customer Persona Map

| Persona | Share | Observed profile | Potential opportunity |
|---|---:|---|---|
| Mainstream Shoppers | 40.5% | Income 55.3k; spending score 49.5 | Test broadly relevant value propositions |
| Premium Enthusiasts | 19.5% | Income 86.5k; spending score 82.1 | Test premium discovery and added-value positioning |
| Emerging Spenders | 11.0% | Younger profile; income 25.7k; spending score 79.4 | Test accessible, value-forward offers |
| Affluent but Cautious | 17.5% | Income 88.2k; spending score 17.1 | Test whether relevant premium discovery increases response |
| Value-Conscious Adults | 11.5% | Older profile; income 26.3k; spending score 20.9 | Test clear, low-risk value offers |

![Final persona map](reports/figures/final_persona_map.png)

Persona labels are deterministic descriptions of the generated profiles. They do not imply loyalty, motivation, retention, or purchase frequency. See the [Persona Dictionary](reports/personas/PERSONA_DICTIONARY.md).

## Marketing Playbook

| Persona | Objective | Campaign hypothesis | Channel | KPI |
|---|---|---|---|---|
| Mainstream Shoppers | Test response to clear value | Measurable value-message experiment | Email / paid social | CTR and conversion rate |
| Premium Enthusiasts | Test added-value relevance | Personalized premium discovery | Email / paid social | CTR and conversion rate |
| Emerging Spenders | Test accessible offers | Value-forward offer experiment | Email / paid social | CTR and conversion rate |
| Affluent but Cautious | Test premium relevance | Personalized premium discovery | Email / paid social | CTR and conversion rate |
| Value-Conscious Adults | Test low-risk incentives | Clear package-value experiment | Email / paid social | CTR and conversion rate |

These are hypotheses for experiments, not claims that a campaign will work. The detailed evidence, priority, and misinterpretation risk are in [MARKETING_PLAYBOOK.md](reports/personas/MARKETING_PLAYBOOK.md).

## Interactive Segment Lab

The Streamlit application has three tabs:

1. **Segment Design Lab** compares scenarios, K, quality, stability, cluster balance, PCA views, and gender dominance.
2. **Persona Explorer** presents persona cards, a normalized heatmap, size distribution, profile map, and comparison control.
3. **Customer Matcher** assigns an entered profile to the nearest saved cluster and returns a testable marketing hypothesis.

Screenshots are not embedded yet because reliable browser capture was not available during validation. Run the application locally to inspect the genuine interface.

## Customer Matcher

```text
Customer profile
      ↓
final-feature scaling
      ↓
nearest saved K-Means center
      ↓
persona profile
      ↓
marketing experiment hypothesis
```

The matcher accepts age, annual income, and spending score. The saved final design currently uses income and spending score; age remains available for descriptive context. It does not predict future purchases or campaign response.

## Reproducing the Experiment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Then run:

```bash
pip install -r requirements.txt
python run_pipeline.py
python -m pytest -q
python -m src.artifact_validation
streamlit run app.py
```

The pipeline, automated tests, validator, model loading, matcher, and Streamlit startup/import paths were verified in the project environment.

### Engineering quality

```bash
python -m ruff check .
python -m pytest --cov=src --cov-report=term-missing
python -m src.artifact_validation
```

CI runs lint, offline fast tests, and artifact validation on Python 3.11. Docker and deployment instructions are documented in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md); direct Python commands remain the supported Windows fallback when Make is unavailable.

## Repository Structure

```text
Customer-Segmentation/
├── app.py
├── run_pipeline.py
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── customer_segmentation_pipeline.py
│   ├── customer_matcher.py
│   └── artifact_validation.py
├── models/
├── reports/
│   ├── diagnostics/
│   ├── figures/
│   ├── metrics/
│   ├── personas/
│   └── validation/
├── docs/
└── tests/
```

## Methodological Limitations

- The public dataset contains only 200 profiles and may not generalize.
- Spending score has limited definition and is not transaction history.
- K-Means assumes standardized Euclidean geometry and approximately compact clusters.
- Results are sensitive to scaling, feature choice, K, and ranking weights.
- Personas are descriptive rather than causal or predictive.
- Campaign ideas are untested hypotheses.
- No external population or campaign-response validation is available.

See [reports/limitations.md](reports/limitations.md) and [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Future Development

- Add transaction-derived RFM and other behavioral features.
- Validate campaigns with response experiments.
- Monitor cluster drift and persona sizes over time.
- Compare density-based, hierarchical, and mixture-model alternatives.
- Test stability on larger and external customer populations.
- Separate persona discovery from campaign-effect measurement.
