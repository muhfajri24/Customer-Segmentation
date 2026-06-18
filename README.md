# Customer Segmentation

This project groups customers by behavioral similarity using unsupervised learning so the business can identify useful segments for targeting, promotions, and decision making.

## What This Project Does

- Cleans and prepares the Mall Customers dataset
- Builds customer segments with `K-Means`
- Compares cluster counts with elbow and silhouette analysis
- Creates labeled customer data, cluster profiles, and presentation-ready visual outputs

## Why It Matters

This project demonstrates a practical unsupervised learning workflow: preparing behavioral data, building customer segments, evaluating clustering quality, and translating the output into interpretable business groups.

## Data Science Focus

- Unsupervised learning with clustering
- Feature scaling and segmentation logic
- Cluster evaluation with elbow and silhouette analysis
- Segment profiling for decision support

## Primary Workflow

Python is the main way to run this project.

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Main entrypoints:

- `run_pipeline.py` for the full segmentation workflow
- `src/customer_segmentation_pipeline.py` for the reusable pipeline logic
- `app.py` for the Streamlit demo

## Optional Notebook

Notebook files are included only as a secondary option for walkthroughs, recruiter demos, or quick testing.

- `notebooks/customer_segmentation_walkthrough.py`
- `notebooks/customer_segmentation_walkthrough.ipynb`
- `notebooks/customer_segmentation_colab.ipynb`

## Dataset

Source dataset: Kaggle `vjchoudhary7/customer-segmentation-tutorial-in-python`

The pipeline downloads the dataset automatically and stages it in `data/raw/`.

## Tools

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- KaggleHub
- Joblib

## Project Structure

```text
Customer Segmentation/
|-- data/
|-- models/
|-- notebooks/
|-- powerbi/
|-- reports/
|-- src/
|   `-- customer_segmentation_pipeline.py
|-- app.py
|-- run_pipeline.py
|-- requirements.txt
`-- README.md
```
