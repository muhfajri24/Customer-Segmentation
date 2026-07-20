# Contributing

## Setup

```bash
python -m venv .venv
python -m pip install -r requirements-dev.txt
```

Activate the environment using `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux.

## Quality checks

```bash
python -m ruff check .
python -m pytest -q
python -m pytest --cov=src --cov-report=term-missing
python -m src.artifact_validation
```

Optional local hooks:

```bash
pre-commit install
pre-commit run --all-files
```

## Pull requests

Keep changes focused, explain any regenerated artifacts, avoid unsupported business claims, and include tests for reusable logic. Do not mix model outputs from different pipeline runs. Confirm that CI, artifact validation, and README links pass before requesting review.
