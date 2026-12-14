# P6.2c voxels and marks at three thresholds (handoff_0025's pass and pooling)

Development chips 0 to 599, inside each run's valid mask. 0.5: the scorer's `logit > 0`, exact counts; split T_1 and best Dice: 0.1-logit histogram edges (`logit >= t`). FP / absent chip: off-target voxels a chip on the 150 absent chips. `m3_t10` from `voxel_tables`; `a3_t10_c2` from `voxel_tables_n9`; `a3_t10` from `voxel_tables`; `a1_t10` from `voxel_tables_n9`; `raw_t10` from `voxel_tables` (`voxels.json` and `marks.json`).

| Run | Weights | Threshold | Logit | p | Voxel P | Voxel R | Voxel Dice | FP voxels / absent chip | Mark recall | Off marks per 16, all / absent / present |
|---|---|---|---|---|---|---|---|---|---|---|
| m3_t10_c2 | ep135 | 0.5 | 0.0 | 0.50000 | 0.255 | 0.984 | 0.405 | 1063.5 | 0.949 | 90.529 / 33.627 / 109.496 |
| m3_t10_c2 | ep135 | split T_1 | 6.3 | 0.99817 | 0.921 | 0.900 | 0.910 | 12.7 | 0.901 | 0.991 / 0.488 / 1.159 |
| m3_t10_c2 | ep135 | best Dice | 6.4 | 0.99834 | 0.925 | 0.895 | 0.910 | 11.8 | 0.900 | 0.933 / 0.468 / 1.088 |
| m3_t10 | ep145 | 0.5 | 0.0 | 0.50000 | 0.233 | 0.982 | 0.376 | 1200.0 | 0.944 | 102.096 / 35.442 / 124.314 |
| m3_t10 | ep145 | split T_1 | 6.2 | 0.99797 | 0.923 | 0.882 | 0.902 | 16.6 | 0.886 | 0.994 / 0.567 / 1.137 |
| m3_t10 | ep145 | best Dice | 6.1 | 0.99776 | 0.918 | 0.886 | 0.902 | 17.7 | 0.888 | 1.060 / 0.587 / 1.218 |
| a3_t10_c2 | ep130 | 0.5 | 0.0 | 0.50000 | 0.248 | 0.978 | 0.395 | 969.3 | 0.933 | 76.730 / 28.832 / 92.696 |
| a3_t10_c2 | ep130 | split T_1 | 7.1 | 0.99918 | 0.942 | 0.832 | 0.884 | 14.7 | 0.860 | 0.959 / 0.663 / 1.057 |
| a3_t10_c2 | ep130 | best Dice | 6.4 | 0.99834 | 0.910 | 0.872 | 0.891 | 21.8 | 0.878 | 1.495 / 0.889 / 1.697 |
| a3_t10 | ep135 | 0.5 | 0.0 | 0.50000 | 0.241 | 0.978 | 0.387 | 1181.8 | 0.932 | 74.770 / 31.700 / 89.127 |
| a3_t10 | ep135 | split T_1 | 6.9 | 0.99899 | 0.944 | 0.807 | 0.870 | 21.6 | 0.841 | 0.955 / 0.784 / 1.012 |
| a3_t10 | ep135 | best Dice | 5.9 | 0.99727 | 0.895 | 0.872 | 0.883 | 34.0 | 0.874 | 1.770 / 1.147 / 1.977 |
| a1_t10 | ep145 | 0.5 | 0.0 | 0.50000 | 0.172 | 0.978 | 0.293 | 3064.7 | 0.930 | 147.515 / 75.610 / 171.483 |
| a1_t10 | ep145 | split T_1 | 7.1 | 0.99918 | 0.960 | 0.803 | 0.874 | 30.6 | 0.825 | 0.983 / 1.050 / 0.961 |
| a1_t10 | ep145 | best Dice | 6.0 | 0.99753 | 0.915 | 0.869 | 0.891 | 59.5 | 0.858 | 2.094 / 2.017 / 2.119 |
| raw_t10 | ep140 | 0.5 | 0.0 | 0.50000 | 0.181 | 0.979 | 0.305 | 2453.8 | 0.935 | 154.981 / 66.433 / 184.497 |
| raw_t10 | ep140 | split T_1 | 8.0 | 0.99966 | 0.962 | 0.731 | 0.831 | 21.6 | 0.792 | 0.991 / 0.750 / 1.072 |
| raw_t10 | ep140 | best Dice | 6.4 | 0.99834 | 0.892 | 0.853 | 0.872 | 54.5 | 0.849 | 2.768 / 1.735 / 3.113 |

## The check at 0.5

| Run | Chips with any difference | Exact on every chip | C1 | C2 | Pass (tp, fp, fn) | Scorer (tp, fp, fn) | Trainer (tp, fp, fn) | Distance to the record | Next nearest, distance | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| m3_t10_c2 | 0 | True | True | True | 998484, 2911408, 16504 | 998484, 2911408, 16504 | 998484, 2911408, 16504 | 0.0e+00 | `ep090`, 6.2e-03 | True |

Check at 0.5 by handoff_0025's rule: all pass = True

