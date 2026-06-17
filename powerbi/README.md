# Power BI Dashboard Guide

This folder contains datasets ready to be imported into Power BI:

- `customer_segmentation_dashboard.csv`
- `summary_by_segment.csv`
- `summary_by_gender.csv`
- `summary_by_income_band.csv`
- `summary_by_age_band.csv`

## Suggested Dashboard Pages

1. Overview
   - KPI cards: Total Customers, Average Income, Average Spending Score, Number of Segments
   - Donut chart: Customer share by segment
   - Bar chart: Average spending score by segment

2. Segment Profile
   - Table: `customer_id`, `gender`, `age`, `annual_income_k`, `spending_score`, `segment_name`
   - Scatter chart: `annual_income_k` vs `spending_score`, colored by `segment_name`
   - Slicers: `segment_name`, `gender_label`, `income_band`, `age_band`

3. Demographic View
   - Bar chart: Average spending score by age band
   - Bar chart: Average spending score by income band
   - Column chart: Customer count by gender

## Suggested DAX Measures

```DAX
Total Customers = COUNTROWS(customer_segmentation_dashboard)
Average Income = AVERAGE(customer_segmentation_dashboard[annual_income_k])
Average Spending Score = AVERAGE(customer_segmentation_dashboard[spending_score])
Number of Segments = DISTINCTCOUNT(customer_segmentation_dashboard[segment_name])
High Spend Customers =
CALCULATE(
    COUNTROWS(customer_segmentation_dashboard),
    customer_segmentation_dashboard[spending_band] = "High Spend"
)
```
