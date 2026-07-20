# Reproducibility

## Supported environment

The project is tested with Python 3.11. Runtime packages are in `requirements.txt`; test and quality tools are in `requirements-dev.txt`.

## Dataset acquisition

The repository contains `data/raw/mall_customers.csv`, a 200-row public Mall Customers extract associated with Kaggle dataset `vjchoudhary7/customer-segmentation-tutorial-in-python`. Normal pipeline and test execution use this local file and require no Kaggle credentials or network access.

## Offline installation and tests

Package installation requires access to a Python package index unless dependencies are already cached. After installation, unit tests, artifact validation, pipeline execution, and Streamlit runtime use local files only.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Fast CI tests exclude the `integration` marker. Synthetic fixtures cover schema and clustering logic without downloading data.

## Pipeline and artifacts

```bash
python run_pipeline.py
python -m src.artifact_validation
```

The pipeline generates comparison metrics, stability results, diagnostics, personas, figures, final models, and metadata. Artifact validation checks schemas and cross-file agreement.

## Determinism

The reference model uses random state 42 and `n_init=20`. Stability analysis evaluates seeds 0, 7, 21, 42, and 99. Persona naming follows deterministic profile rules. K-Means remains sensitive to initialization in general, which is why assignment agreement is measured across seeds.

Small numeric differences may occur across operating systems or major numerical-library versions, although selected results should remain consistent under compatible package versions. Regenerate related artifacts as one set rather than mixing runs.

## Notebook status

`customer_segmentation_walkthrough.ipynb` is the canonical local walkthrough. `customer_segmentation_colab.ipynb` is a separate Colab-oriented variant rather than the production pipeline. The notebooks are not byte-identical, contain no saved error outputs or local absolute paths, and should direct substantive reruns through `python run_pipeline.py`.
