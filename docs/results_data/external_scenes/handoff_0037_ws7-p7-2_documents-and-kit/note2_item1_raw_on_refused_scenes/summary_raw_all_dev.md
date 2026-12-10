# Chip scores, development

T_1: one off-target mark per 16 chip-frames. 'Split T_1' is pooled over every chip of the split, present and absent; 'own T_1' over the group alone. Recall is of counted visible target-frames. 'No score' target-frames are counted apart, never as misses.

## S3_raw (model), counted region

| group | chips | frames | counted TFs | no-score TFs | split T_1 | recall at split T_1 | own T_1 | recall at own T_1 | median chip own T_1 | median chip recall at own T_1 |
|---|---|---|---|---|---|---|---|---|---|---|
| all_all | 4 | 256 | 79 | 0 | 0.4 | 0.000 | 0.4 | 0.000 | 0.3 | 0.000 |
| all_0 | 1 | 64 | 18 | 0 | 0.4 | 0.000 | 0.3 | 0.000 | 0.3 | 0.000 |
| all_1 | 1 | 64 | 6 | 0 | 0.4 | 0.000 | 0.4 | 0.000 | 0.4 | 0.000 |
| all_2 | 2 | 128 | 55 | 0 | 0.4 | 0.000 | 0.2 | 0.000 | 0.2 | 0.000 |
| gs_all | 2 | 128 | 55 | 0 | 0.4 | 0.000 | 0.2 | 0.000 | 0.2 | 0.000 |
| gs_2 | 2 | 128 | 55 | 0 | 0.4 | 0.000 | 0.2 | 0.000 | 0.2 | 0.000 |
| tr_all | 2 | 128 | 24 | 0 | 0.4 | 0.000 | 0.4 | 0.000 | 0.4 | 0.000 |
| tr_0 | 1 | 64 | 18 | 0 | 0.4 | 0.000 | 0.3 | 0.000 | 0.3 | 0.000 |
| tr_1 | 1 | 64 | 6 | 0 | 0.4 | 0.000 | 0.4 | 0.000 | 0.4 | 0.000 |

