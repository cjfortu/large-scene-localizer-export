# P6.2c training side (handoff_0023 section 5.7)

Mean chip recall at own T_1 on chips 600 to 2399 (T1's training chips, also in T4 and T10) beside the development chips 0 to 599, the same weights, each over its own counted region. Gap = training minus development.

| Run | Weights | Group | Training chips | Training | Development | Gap | Training split T_1 | Training recall at split T_1 | Source |
|---|---|---|---|---|---|---|---|---|---|
| `m3_t10_c2` | ep135 (135) | all | 1319 | 0.875 | 0.850 | 0.025 | 6.0 | 0.910 | this phase |
| `m3_t10_c2` | ep135 (135) | 0 layers | 261 | 0.996 | 0.997 | -0.001 | 6.0 | 0.992 | this phase |
| `m3_t10_c2` | ep135 (135) | 1 layer | 528 | 0.905 | 0.898 | 0.007 | 6.0 | 0.923 | this phase |
| `m3_t10_c2` | ep135 (135) | 2 layers | 530 | 0.786 | 0.730 | 0.056 | 6.0 | 0.844 | this phase |
| `m3_t10` | ep145 (145) | all | 1319 | 0.859 | 0.835 | 0.023 | 6.0 | 0.892 | `training_side/training_side.csv` |
| `m3_t10` | ep145 (145) | 0 layers | 261 | 0.995 | 0.996 | -0.001 | 6.0 | 0.989 | `training_side/training_side.csv` |
| `m3_t10` | ep145 (145) | 1 layer | 528 | 0.892 | 0.880 | 0.012 | 6.0 | 0.906 | `training_side/training_side.csv` |
| `m3_t10` | ep145 (145) | 2 layers | 530 | 0.758 | 0.713 | 0.046 | 6.0 | 0.816 | `training_side/training_side.csv` |
| `a3_t10_c2` | ep130 (130) | all | 1306 | 0.841 | 0.824 | 0.017 | 7.1 | 0.868 | `training_side_n9/training_side.csv` |
| `a3_t10_c2` | ep130 (130) | 0 layers | 258 | 0.985 | 0.984 | 0.002 | 7.1 | 0.971 | `training_side_n9/training_side.csv` |
| `a3_t10_c2` | ep130 (130) | 1 layer | 520 | 0.882 | 0.887 | -0.005 | 7.1 | 0.885 | `training_side_n9/training_side.csv` |
| `a3_t10_c2` | ep130 (130) | 2 layers | 528 | 0.731 | 0.684 | 0.048 | 7.1 | 0.788 | `training_side_n9/training_side.csv` |
| `a1_t10` | ep145 (145) | all | 1319 | 0.810 | 0.785 | 0.025 | 6.8 | 0.834 | `training_side_n9/training_side.csv` |
| `a1_t10` | ep145 (145) | 0 layers | 261 | 0.994 | 0.996 | -0.001 | 6.8 | 0.979 | `training_side_n9/training_side.csv` |
| `a1_t10` | ep145 (145) | 1 layer | 528 | 0.846 | 0.834 | 0.013 | 6.8 | 0.842 | `training_side_n9/training_side.csv` |
| `a1_t10` | ep145 (145) | 2 layers | 530 | 0.683 | 0.633 | 0.050 | 6.8 | 0.738 | `training_side_n9/training_side.csv` |
| `a3_t10` | ep135 (135) | all | 1306 | 0.827 | 0.818 | 0.008 | 6.9 | 0.848 | `training_side/training_side.csv` |
| `a3_t10` | ep135 (135) | 0 layers | 258 | 0.980 | 0.985 | -0.006 | 6.9 | 0.964 | `training_side/training_side.csv` |
| `a3_t10` | ep135 (135) | 1 layer | 520 | 0.867 | 0.878 | -0.011 | 6.9 | 0.864 | `training_side/training_side.csv` |
| `a3_t10` | ep135 (135) | 2 layers | 528 | 0.712 | 0.676 | 0.036 | 6.9 | 0.760 | `training_side/training_side.csv` |
| `raw_t10` | ep140 (140) | all | 1319 | 0.806 | 0.774 | 0.032 | 7.5 | 0.815 | `training_side/training_side.csv` |
| `raw_t10` | ep140 (140) | 0 layers | 261 | 0.972 | 0.969 | 0.003 | 7.5 | 0.937 | `training_side/training_side.csv` |
| `raw_t10` | ep140 (140) | 1 layer | 528 | 0.831 | 0.822 | 0.009 | 7.5 | 0.821 | `training_side/training_side.csv` |
| `raw_t10` | ep140 (140) | 2 layers | 530 | 0.699 | 0.632 | 0.067 | 7.5 | 0.734 | `training_side/training_side.csv` |

From each arm's `history.jsonl`, no scoring: micro-Dice, precision and recall at probability 0.5 on the epoch's 1800 training chips and on the 600 development chips, and `sample_dice_valid`.

| Run | Epoch | Train Dice / P / R | Dev Dice / P / R | sample_dice_valid train / dev |
|---|---|---|---|---|
| `m3_t10_c2` | 135 (chosen) | 0.413 / 0.261 / 0.990 | 0.405 / 0.255 / 0.984 | 0.373 / 0.354 |
| `m3_t10_c2` | 150 | 0.395 / 0.247 / 0.990 | 0.413 / 0.261 / 0.984 | 0.374 / 0.353 |

