# Gender Diagnostic Summary

Gender dianalisis sebagai isu dominasi fitur dan desain segmentasi; bukan klaim fairness.

| scenario_id           | scenario_label        |   cluster_count |   gender_pure_cluster_count |   gender_pure_cluster_share |   cramers_v_gender_cluster |   mean_cluster_gender_entropy_bits |   mean_gender_share_of_pairwise_squared_distance |
|:----------------------|:----------------------|----------------:|----------------------------:|----------------------------:|---------------------------:|-----------------------------------:|-------------------------------------------------:|
| classic_marketing_map | Classic Marketing Map |               5 |                           0 |                         0   |                   0.105642 |                          0.981439  |                                       nan        |
| lifecycle_persona     | Lifecycle Persona     |               6 |                           0 |                         0   |                   0.136744 |                          0.974935  |                                       nan        |
| gender_diagnostic     | Gender Diagnostic     |              10 |                           9 |                         0.9 |                   0.990534 |                          0.0371232 |                                         0.238502 |

Cramér's V mendekati 1 menandakan asosiasi kuat; entropy mendekati 0 menandakan cluster homogen.
