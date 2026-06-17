# Customer Segmentation

This project groups customers based on behavioral similarity using unsupervised learning. It is designed as a portfolio-ready segmentation project that is easy to run, easy to explain, and comfortable to demo for recruiters, hiring managers, or non-technical stakeholders.

## Repository Summary

- End-to-end customer segmentation workflow using the Mall Customers dataset from Kaggle
- K-Means clustering with cluster-count comparison using silhouette and elbow analysis
- PCA-based cluster visualization for presentation and storytelling
- Exported cluster profiles, labeled customer data, business summary, and Colab-friendly notebook
- Local notebook, Streamlit dashboard, and Power BI-ready outputs for portfolio presentation

## Business Goal

Segment customers based on age, income, spending behavior, and gender so the business can personalize campaigns, improve targeting, and identify high-value customer groups more clearly.

## Why This Project Matters

Customer segmentation is a practical analytics use case because businesses rarely want to market to every customer in the same way. Segmenting the customer base helps teams:

- prioritize valuable customer groups
- tailor promotions and loyalty strategies
- identify underperforming segments
- build more focused campaign messaging
- support merchandising and pricing decisions

That makes this project a strong portfolio example because the output is directly connected to real business action.

## Skills Demonstrated

- Unsupervised Learning
- K-Means Clustering
- Customer Analytics
- Feature Scaling
- PCA Visualization
- Business Insight

## Tools Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- KaggleHub
- Joblib

## Dataset

This project uses the Kaggle dataset:

`vjchoudhary7/customer-segmentation-tutorial-in-python`

The dataset is downloaded automatically in the pipeline with:

```python
import kagglehub

path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
print("Path to dataset files:", path)
```

Main table used in this project:

- `Mall_Customers.csv` or the equivalent CSV discovered in the KaggleHub download folder

## Project Outcome

The project:

1. Downloads and stages the raw dataset automatically.
2. Cleans and standardizes the customer table.
3. Scales the behavioral variables used for clustering.
4. Compares multiple K-Means cluster counts.
5. Selects the best cluster count using silhouette score.
6. Generates business-friendly segment names and cluster profiles.
7. Creates PCA visualization and presentation-ready charts.
8. Exports labeled data, metrics, figures, and summary files.

## Current Result

From the latest successful local run:

- Best cluster count by silhouette score: `8`
- Best silhouette score: `0.3880`
- Calinski-Harabasz score: `82.42`
- PCA explained variance for 2D view: `59.92%`
- Highest-spending segment: `Adult Affluent High-Spend Men`
- Lowest-spending segment: `Adult Affluent Low-Spend Men`

Latest cluster-count comparison:

| Cluster Count | Inertia | Silhouette Score | Calinski-Harabasz |
|---:|---:|---:|---:|
| 2 | 588.80 | 0.2518 | 71.02 |
| 3 | 476.79 | 0.2595 | 66.77 |
| 4 | 386.83 | 0.3012 | 69.78 |
| 5 | 327.35 | 0.3144 | 70.39 |
| 6 | 275.05 | 0.3347 | 74.05 |
| 7 | 236.20 | 0.3574 | 76.78 |
| 8 | 199.75 | 0.3880 | 82.42 |

## Project Structure

```text
Customer Segmentation/
|-- data/
|   |-- raw/
|   |-- processed/
|-- models/
|-- notebooks/
|   |-- customer_segmentation_walkthrough.py
|   |-- customer_segmentation_walkthrough.ipynb
|   |-- customer_segmentation_colab.ipynb
|-- powerbi/
|-- reports/
|   |-- figures/
|-- src/
|   |-- customer_segmentation_pipeline.py
|-- app.py
|-- run_pipeline.py
|-- requirements.txt
|-- README.md
```

## Segmentation Approach

### 1. Data Preparation

The project standardizes the original customer table into a clean behavioral dataset with these main fields:

- age
- annual income
- spending score
- gender

An encoded gender feature is added so K-Means can use it together with the numeric behavioral variables.

### 2. Feature Scaling

K-Means depends on distance calculations, so the clustering features are standardized before training. This keeps variables with larger raw ranges from dominating the segmentation.

### 3. Cluster Count Selection

Several candidate `K` values are tested. The project saves:

- inertia for elbow analysis
- silhouette score
- Calinski-Harabasz score

The final cluster count is selected using the best silhouette score.

### 4. PCA Visualization

The standardized customer features are projected into 2 dimensions using PCA. This makes the cluster separation easier to present during demos and portfolio walkthroughs.

## Key Deliverables

After running the project, these outputs are generated automatically:

### Processed data

- `data/processed/customer_segmentation_cleaned.csv`
- `data/processed/customer_segments_labeled.csv`

### Validation and reporting

- `reports/metrics_summary.csv`
- `reports/cluster_profile_summary.csv`
- `reports/business_summary.md`
- `reports/project_summary.json`

### Charts

- `reports/figures/feature_distributions.png`
- `reports/figures/elbow_curve.png`
- `reports/figures/silhouette_scores.png`
- `reports/figures/income_spending_clusters.png`
- `reports/figures/pca_cluster_visualization.png`
- `reports/figures/segment_sizes.png`

### Saved models

- `models/feature_scaler.joblib`
- `models/kmeans_model.joblib`
- `models/pca_model.joblib`

### Dashboard assets

- `app.py`
- `powerbi/customer_segmentation_dashboard.csv`
- `powerbi/summary_by_segment.csv`
- `powerbi/summary_by_gender.csv`
- `powerbi/summary_by_income_band.csv`
- `powerbi/summary_by_age_band.csv`
- `powerbi/README.md`

## How to Run Locally

### 1. Open the project folder

```powershell
cd "Customer Segmentation"
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run the full pipeline

```powershell
python run_pipeline.py
```

This command will:

- download the dataset
- clean and scale the data
- compare several cluster counts
- fit the best K-Means model
- generate the PCA cluster visualization
- export charts and summary files

## Quick Files to Open

If you want a fast portfolio walkthrough, start with these files:

1. `README.md`
2. `reports/figures/pca_cluster_visualization.png`
3. `reports/cluster_profile_summary.csv`
4. `data/processed/customer_segments_labeled.csv`
5. `reports/business_summary.md`

## Notebook-Style Walkthrough for Demo Use

The easiest file to present during a demo is:

- `notebooks/customer_segmentation_walkthrough.py`
- `notebooks/customer_segmentation_walkthrough.ipynb`

This file uses the `# %%` format, which means it behaves like a notebook in VS Code.

### How to use it in VS Code

1. Open `notebooks/customer_segmentation_walkthrough.py`
2. Make sure the Python and Jupyter extensions are installed
3. Select the same Python environment used for the project
4. Click `Run Cell` step by step

### Why this is useful for a portfolio demo

It lets you explain the work in a simple narrative:

1. download the dataset
2. inspect the customer table
3. explain why the features are scaled
4. compare candidate cluster counts
5. show the PCA cluster visualization
6. explain each segment in business language
7. close with marketing or retention actions

## Google Colab Version

A Colab-ready notebook is included:

- `notebooks/customer_segmentation_colab.ipynb`

## Streamlit Dashboard

A simple interactive dashboard is included:

- `app.py`

### How to run it

```powershell
streamlit run app.py
```

### What it shows

- KPI cards for customer count, average income, and average spending
- Cluster quality metrics
- Segment profile table
- Income vs spending scatter plot
- PCA cluster visualization
- Filterable customer table

## Power BI-ready Output

The pipeline also generates flat files for Power BI in the `powerbi/` folder:

- `customer_segmentation_dashboard.csv`
- `summary_by_segment.csv`
- `summary_by_gender.csv`
- `summary_by_income_band.csv`
- `summary_by_age_band.csv`

See also:

- `powerbi/README.md`

### How to use it in Google Colab

Option 1:

1. Upload the full project folder to Google Drive or GitHub first
2. Open `notebooks/customer_segmentation_colab.ipynb` in Colab
3. Run the install cell
4. Make sure the `src/` folder is available in the same runtime
5. Run the notebook cells from top to bottom

Option 2:

1. Open Colab
2. Upload the notebook file
3. Upload the `src/` folder and any required project files
4. Run the notebook cells from top to bottom

### Colab note

Because the notebook imports the pipeline from `src/customer_segmentation_pipeline.py`, the `src/` folder must be present in the runtime. This keeps the Colab version aligned with the local project instead of duplicating logic.
The notebook now checks several candidate project folders first, then clones the default GitHub repository into `/content/Customer-Segmentation` if the source files are still missing.

## Recommended Demo Flow

If you want the project to feel smooth during a live demo, use this order:

1. Start with the business problem: not all customers behave the same way.
2. Show the income and spending distributions.
3. Explain that K-Means is tested with several candidate cluster counts.
4. Open the elbow and silhouette charts to justify the selected `K`.
5. Show the PCA visualization to make the segmentation easy to understand visually.
6. Open `reports/cluster_profile_summary.csv` and translate each cluster into business language.
7. Close with recommended actions for high-value and low-engagement segments.

## What Makes This Portfolio Project Strong

- It solves a very common business analytics problem.
- It uses unsupervised learning instead of only descriptive charts.
- It includes a clear rule for selecting the cluster count.
- It translates clusters into business-friendly segment names.
- It includes PCA visualization for a stronger demo story.
- It supports both local and Colab-friendly workflows.

## Possible Future Improvements

- add RFM features from transaction-level data
- compare K-Means with hierarchical clustering or DBSCAN
- add a Streamlit dashboard for interactive filtering
- build campaign recommendations per segment
- connect the output to Power BI for segment tracking

## Best Way to Present This Project

If your goal is to impress recruiters or hiring managers, focus on these three messages:

1. You understand how to group customers from behavioral data.
2. You know how to justify a clustering choice with metrics and visualization.
3. You can translate unsupervised learning results into business action.

That combination usually makes the project much stronger than just showing the code.
