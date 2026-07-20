# Deployment Guide

## Required artifacts

The Streamlit app is offline at runtime. It requires the committed files under `data/processed`, `models`, `reports/metrics`, `reports/diagnostics`, and `reports/personas`. Validate them before deployment:

```bash
python -m src.artifact_validation
```

## Local

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Docker

```bash
docker build -t customer-segment-design-lab .
docker run --rm -p 8501:8501 customer-segment-design-lab
```

The image includes committed artifacts and does not contact Kaggle or require credentials at startup. The container runs as an unprivileged user.

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. In Streamlit Community Cloud, select the repository, branch, and `app.py`.
3. Use Python 3.11 when the platform allows version selection.
4. Deploy without secrets; this application needs none.
5. Confirm all generated artifacts required by `app.py` are committed.

No public deployment URL currently exists. The app serves a static experiment snapshot rather than live customer data.

## Troubleshooting

- Missing-artifact message: run the pipeline locally, validate, and commit the regenerated artifacts.
- Incompatible model: regenerate the scaler, model, metadata, personas, and labeled data together.
- Platform dependency failure: install from `requirements.txt`, not `requirements-dev.txt`.
