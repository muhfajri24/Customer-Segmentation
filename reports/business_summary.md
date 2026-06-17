# Customer Segmentation Business Summary

## Segmentation Goal

Group customers based on behavioral similarity so the business can tailor promotions, retention strategy, and merchandising decisions for each segment.

## Best Cluster Configuration

- Selected clusters: `8`
- Selection rule: highest `silhouette_score`
- Silhouette score: `0.3880`
- Calinski-Harabasz score: `82.42`
- PCA explained variance: `59.92%`

Cluster comparison:

|   cluster_count |   inertia |   silhouette_score |   calinski_harabasz_score |
|----------------:|----------:|-------------------:|--------------------------:|
|               2 |   588.803 |           0.251815 |                   71.0205 |
|               3 |   476.788 |           0.259513 |                   66.7728 |
|               4 |   386.828 |           0.301232 |                   69.7826 |
|               5 |   327.351 |           0.314376 |                   70.388  |
|               6 |   275.05  |           0.334738 |                   74.0522 |
|               7 |   236.205 |           0.357377 |                   76.7783 |
|               8 |   199.75  |           0.387993 |                   82.4228 |

## Segment Snapshot

|   cluster | segment_name                           |   customer_count |   customer_share |   age_mean |   annual_income_k_mean |   spending_score_mean |
|----------:|:---------------------------------------|-----------------:|-----------------:|-----------:|-----------------------:|----------------------:|
|         0 | Adult Affluent High-Spend Men          |               18 |            0.09  |    33.2778 |                87.1111 |               82.6667 |
|         1 | Mature Mid-Income Balanced-Spend Women |               37 |            0.185 |    50.9189 |                47.1892 |               40.7568 |
|         2 | Adult Affluent Low-Spend Men           |               19 |            0.095 |    38.4737 |                85.8947 |               14.2105 |
|         3 | Young Mid-Income High-Spend Men        |               24 |            0.12  |    25.25   |                41.25   |               60.9167 |
|         4 | Young Mid-Income Balanced-Spend Women  |               34 |            0.17  |    26      |                39.5294 |               59.5    |
|         5 | Young Mainstream High-Spend Women      |               22 |            0.11  |    32.5455 |                85.2727 |               80.5909 |
|         6 | Mature Mainstream Low-Spend Men        |               27 |            0.135 |    58.037  |                47.6296 |               38.8519 |
|         7 | Mature Affluent Low-Spend Women        |               19 |            0.095 |    41.2105 |                87.8947 |               24.5789 |

## Key Business Insights

1. `Adult Affluent High-Spend Men` has the highest average spending score, making it a strong target for premium bundles, loyalty perks, and VIP-style communication.
2. `Adult Affluent Low-Spend Men` spends the least on average, so activation campaigns should focus on personalized offers, low-risk upsell items, and message testing.
3. Customer segmentation helps marketing avoid one-size-fits-all campaigns because each group shows a different mix of age, income, and spending intensity.

## Recommended Demo Narrative

1. Start with the customer distribution and explain the business goal.
2. Show the elbow and silhouette charts to justify the chosen number of clusters.
3. Open the PCA cluster visualization to show how the customer groups separate.
4. Review `reports/cluster_profile_summary.csv` to explain each segment in business language.
5. Close with what actions the business should take for the highest-value and lowest-engagement segments.
