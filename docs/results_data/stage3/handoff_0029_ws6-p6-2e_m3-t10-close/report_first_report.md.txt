# WS6 P6.2e, `m3_t10` on the development chips: first report

Development chips 0 to 599 of `layered_v2_128x128x64` and its residual set; every kept checkpoint of `m3_t10` scored by `scripts/segmenter/score_chips.py` as it is on `main`, unedited (`scripts/home/ws6_p6_2c_score_dev.sh m3_t10`), pooled here by the scorer's own `summarize` through `ws6_p6_2c_tables.digest` (`scripts/home/ws6_p6_2e_tables_m3.py`). `m3_t10` is counted as the raw arm (spec_0005 D16): its own region is the whole counted region, the raw region. A residual arm's own region is where it has an input. T_1 in logit; the split's T_1 is one threshold over all 600 chips of that run and region. Chips = chips holding a counted visible target-frame with a score. The five single-input runs are read again from their per-chip files; `reproduce.json` shows their numbers equal the recorded digests key for key.

Runs: `m3_t10` P6.2e, the raw chip, A3 and A1 together (5 channels), T10, 150 epochs from random weights, `a3_t10`'s recipe; `a3_t10` A3, T10, 150 epochs from random weights (session_0024 section 10); `raw_t10` raw, T10, 150 epochs from random weights (session_0024 section 10); `a1_t10` A1, T10, 150 epochs from random weights (handoff_0028); `a3_t10_c2` A3, T10, a second cycle from `a3_t10` `ep150.pth` at 1e-3 (handoff_0028); `a3_t10_c2g` A3, T10, a second cycle from `a3_t10` `ep150.pth` at 1e-4 (handoff_0028).

## 1. `m3_t10`'s chosen weights (Note 1 item 1)

| Arm | Chosen | Epoch | sha256 | Decided by | Tied in every key with | Mean own T_1 | Runner-up | Its mean | best_dev_micro_dice epoch |
|---|---|---|---|---|---|---|---|---|---|
| `m3_t10` | `ep145.pth` | 145 | `db9a1ff2e080fcef6bbcd3dd36b973bee9fbfefc7e87203b2de204668674b9cc` | mean_chip_recall_at_own_T1 | - | 0.8353 | `ep135` (epoch 135) | 0.8338 | 64 |

Each statistic alone would choose (`by_statistic` of `choose.json`): mean_chip_recall_at_own_T1 `ep145` (0.8353); recall_at_split_T1 `ep130` (0.8861); micro_dice `best_dev_micro_dice` (0.4066).

## 2. The chosen weights of every run

### Chosen weights over `a1_and_a3`, by cloud-layer count

| Run | Checkpoint | Epoch | Group | Chips | Mean own T_1 | Median own T_1 | Split T_1 | Recall at split T_1 |
|---|---|---|---|---|---|---|---|---|
| `m3_t10` | ep145 (chosen) | 145 | all | 436 | 0.8430 | 0.9786 | 6.1 | 0.8922 |
| `m3_t10` | ep145 (chosen) | 145 | 0 layers | 85 | 0.9961 | 1.0000 | 6.1 | 0.9938 |
| `m3_t10` | ep145 (chosen) | 145 | 1 layer | 177 | 0.8906 | 0.9843 | 6.1 | 0.9170 |
| `m3_t10` | ep145 (chosen) | 145 | 2 layers | 174 | 0.7196 | 0.8266 | 6.1 | 0.7902 |
| `a3_t10` | ep135 (chosen) | 135 | all | 436 | 0.8187 | 0.9496 | 6.9 | 0.8415 |
| `a3_t10` | ep135 (chosen) | 135 | 0 layers | 85 | 0.9856 | 1.0000 | 6.9 | 0.9750 |
| `a3_t10` | ep135 (chosen) | 135 | 1 layer | 177 | 0.8782 | 0.9689 | 6.9 | 0.8794 |
| `a3_t10` | ep135 (chosen) | 135 | 2 layers | 174 | 0.6765 | 0.7301 | 6.9 | 0.7010 |
| `raw_t10` | ep140 (chosen) | 140 | all | 436 | 0.7805 | 0.9173 | 8.0 | 0.7977 |
| `raw_t10` | ep140 (chosen) | 140 | 0 layers | 85 | 0.9634 | 1.0000 | 8.0 | 0.9469 |
| `raw_t10` | ep140 (chosen) | 140 | 1 layer | 177 | 0.8379 | 0.9580 | 8.0 | 0.8306 |
| `raw_t10` | ep140 (chosen) | 140 | 2 layers | 174 | 0.6327 | 0.6775 | 8.0 | 0.6520 |
| `a1_t10` | ep145 (chosen) | 145 | all | 436 | 0.7898 | 0.9512 | 7.1 | 0.8277 |
| `a1_t10` | ep145 (chosen) | 145 | 0 layers | 85 | 0.9958 | 1.0000 | 7.1 | 0.9838 |
| `a1_t10` | ep145 (chosen) | 145 | 1 layer | 177 | 0.8447 | 0.9650 | 7.1 | 0.8556 |
| `a1_t10` | ep145 (chosen) | 145 | 2 layers | 174 | 0.6333 | 0.6882 | 7.1 | 0.6834 |
| `a3_t10_c2` | ep130 (chosen) | 130 | all | 436 | 0.8246 | 0.9649 | 7.1 | 0.8602 |
| `a3_t10_c2` | ep130 (chosen) | 130 | 0 layers | 85 | 0.9836 | 1.0000 | 7.1 | 0.9834 |
| `a3_t10_c2` | ep130 (chosen) | 130 | 1 layer | 177 | 0.8867 | 0.9742 | 7.1 | 0.8943 |
| `a3_t10_c2` | ep130 (chosen) | 130 | 2 layers | 174 | 0.6839 | 0.7473 | 7.1 | 0.7315 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | all | 436 | 0.8211 | 0.9569 | 7.0 | 0.8529 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | 0 layers | 85 | 0.9833 | 1.0000 | 7.0 | 0.9815 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | 1 layer | 177 | 0.8798 | 0.9706 | 7.0 | 0.8888 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | 2 layers | 174 | 0.6820 | 0.7457 | 7.0 | 0.7183 |

### Chosen weights over `a1_and_a3`, by the target's light (all chips, recall at the split's T_1)

| Run | Checkpoint | < 2 sigma | 2 to 4 sigma | 4 to 8 sigma | >= 8 sigma |
|---|---|---|---|---|---|
| `m3_t10` | ep145 (chosen) | 0.166 (557/3360) | 0.415 (1872/4515) | 0.872 (11104/12737) | 0.984 (51964/52797) |
| `a3_t10` | ep135 (chosen) | 0.068 (230/3360) | 0.273 (1233/4515) | 0.750 (9550/12737) | 0.961 (50764/52797) |
| `raw_t10` | ep140 (chosen) | 0.058 (195/3360) | 0.183 (828/4515) | 0.604 (7694/12737) | 0.944 (49840/52797) |
| `a1_t10` | ep145 (chosen) | 0.075 (253/3360) | 0.214 (964/4515) | 0.695 (8852/12737) | 0.960 (50694/52797) |
| `a3_t10_c2` | ep130 (chosen) | 0.106 (355/3360) | 0.342 (1542/4515) | 0.791 (10077/12737) | 0.969 (51172/52797) |
| `a3_t10_c2g` | ep130 (chosen) | 0.090 (304/3360) | 0.309 (1394/4515) | 0.778 (9905/12737) | 0.966 (51011/52797) |

Each cell: recall (hit/counted target-frames).

### Chosen weights over `a1_and_a3`, followed targets apart (all chips)

| Run | Checkpoint | Followed, own T_1 | Others, own T_1 | Followed, split T_1 | Others, split T_1 |
|---|---|---|---|---|---|
| `m3_t10` | ep145 (chosen) | 0.885 (3739/4227) | 0.883 (61076/69182) | 0.916 (3874/4227) | 0.891 (61623/69182) |
| `a3_t10` | ep135 (chosen) | 0.841 (3555/4227) | 0.852 (58914/69182) | 0.853 (3605/4227) | 0.841 (58172/69182) |
| `raw_t10` | ep140 (chosen) | 0.779 (3292/4227) | 0.823 (56950/69182) | 0.768 (3246/4227) | 0.799 (55311/69182) |
| `a1_t10` | ep145 (chosen) | 0.787 (3325/4227) | 0.842 (58275/69182) | 0.805 (3403/4227) | 0.829 (57360/69182) |
| `a3_t10_c2` | ep130 (chosen) | 0.854 (3610/4227) | 0.859 (59440/69182) | 0.880 (3718/4227) | 0.859 (59428/69182) |
| `a3_t10_c2g` | ep130 (chosen) | 0.839 (3547/4227) | 0.856 (59201/69182) | 0.866 (3661/4227) | 0.852 (58953/69182) |

Own T_1: each chip's own T_1, hits pooled over chips. Each cell: recall (hit/counted).

### Chosen weights, each over its own counted region (the raw region for `m3_t10` and `raw_t10`), by cloud-layer count

| Run | Checkpoint | Epoch | Group | Chips | Mean own T_1 | Median own T_1 | Split T_1 | Recall at split T_1 |
|---|---|---|---|---|---|---|---|---|
| `m3_t10` | ep145 (chosen) | 145 | all | 441 | 0.8353 | 0.9722 | 6.2 | 0.8859 |
| `m3_t10` | ep145 (chosen) | 145 | 0 layers | 85 | 0.9959 | 1.0000 | 6.2 | 0.9932 |
| `m3_t10` | ep145 (chosen) | 145 | 1 layer | 180 | 0.8795 | 0.9810 | 6.2 | 0.9097 |
| `m3_t10` | ep145 (chosen) | 145 | 2 layers | 176 | 0.7125 | 0.8146 | 6.2 | 0.7807 |
| `a3_t10` | ep135 (chosen) | 135 | all | 436 | 0.8184 | 0.9496 | 6.9 | 0.8414 |
| `a3_t10` | ep135 (chosen) | 135 | 0 layers | 85 | 0.9854 | 1.0000 | 6.9 | 0.9751 |
| `a3_t10` | ep135 (chosen) | 135 | 1 layer | 177 | 0.8780 | 0.9681 | 6.9 | 0.8792 |
| `a3_t10` | ep135 (chosen) | 135 | 2 layers | 174 | 0.6762 | 0.7301 | 6.9 | 0.7008 |
| `raw_t10` | ep140 (chosen) | 140 | all | 441 | 0.7744 | 0.9113 | 8.0 | 0.7922 |
| `raw_t10` | ep140 (chosen) | 140 | 0 layers | 85 | 0.9687 | 0.9973 | 8.0 | 0.9436 |
| `raw_t10` | ep140 (chosen) | 140 | 1 layer | 180 | 0.8217 | 0.9402 | 8.0 | 0.8237 |
| `raw_t10` | ep140 (chosen) | 140 | 2 layers | 176 | 0.6322 | 0.6953 | 8.0 | 0.6463 |
| `a1_t10` | ep145 (chosen) | 145 | all | 441 | 0.7846 | 0.9394 | 7.1 | 0.8245 |
| `a1_t10` | ep145 (chosen) | 145 | 0 layers | 85 | 0.9955 | 1.0000 | 7.1 | 0.9841 |
| `a1_t10` | ep145 (chosen) | 145 | 1 layer | 180 | 0.8337 | 0.9595 | 7.1 | 0.8511 |
| `a1_t10` | ep145 (chosen) | 145 | 2 layers | 176 | 0.6326 | 0.6906 | 7.1 | 0.6787 |
| `a3_t10_c2` | ep130 (chosen) | 130 | all | 436 | 0.8245 | 0.9649 | 7.1 | 0.8600 |
| `a3_t10_c2` | ep130 (chosen) | 130 | 0 layers | 85 | 0.9836 | 1.0000 | 7.1 | 0.9834 |
| `a3_t10_c2` | ep130 (chosen) | 130 | 1 layer | 177 | 0.8866 | 0.9742 | 7.1 | 0.8941 |
| `a3_t10_c2` | ep130 (chosen) | 130 | 2 layers | 174 | 0.6836 | 0.7494 | 7.1 | 0.7313 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | all | 436 | 0.8207 | 0.9569 | 7.0 | 0.8528 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | 0 layers | 85 | 0.9832 | 1.0000 | 7.0 | 0.9815 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | 1 layer | 177 | 0.8797 | 0.9706 | 7.0 | 0.8887 |
| `a3_t10_c2g` | ep130 (chosen) | 130 | 2 layers | 174 | 0.6812 | 0.7457 | 7.0 | 0.7181 |

### Chosen weights, each over its own counted region (the raw region for `m3_t10` and `raw_t10`), by the target's light (all chips, recall at the split's T_1)

| Run | Checkpoint | < 2 sigma | 2 to 4 sigma | 4 to 8 sigma | >= 8 sigma |
|---|---|---|---|---|---|
| `m3_t10` | ep145 (chosen) | 0.149 (541/3635) | 0.386 (1885/4889) | 0.859 (11792/13733) | 0.982 (56084/57100) |
| `a3_t10` | ep135 (chosen) | 0.068 (230/3364) | 0.273 (1233/4520) | 0.750 (9551/12738) | 0.961 (50786/52828) |
| `raw_t10` | ep140 (chosen) | 0.054 (197/3635) | 0.175 (854/4889) | 0.592 (8129/13733) | 0.940 (53688/57100) |
| `a1_t10` | ep145 (chosen) | 0.071 (259/3627) | 0.205 (998/4875) | 0.688 (9448/13723) | 0.958 (54596/56973) |
| `a3_t10_c2` | ep130 (chosen) | 0.106 (355/3364) | 0.341 (1542/4520) | 0.791 (10077/12738) | 0.969 (51194/52828) |
| `a3_t10_c2g` | ep130 (chosen) | 0.090 (304/3364) | 0.309 (1395/4520) | 0.778 (9906/12738) | 0.966 (51033/52828) |

Each cell: recall (hit/counted target-frames).

### Chosen weights, each over its own counted region (the raw region for `m3_t10` and `raw_t10`), followed targets apart (all chips)

| Run | Checkpoint | Followed, own T_1 | Others, own T_1 | Followed, split T_1 | Others, split T_1 |
|---|---|---|---|---|---|
| `m3_t10` | ep145 (chosen) | 0.884 (4030/4559) | 0.880 (65792/74798) | 0.912 (4160/4559) | 0.884 (66142/74798) |
| `a3_t10` | ep135 (chosen) | 0.840 (3555/4230) | 0.851 (58920/69220) | 0.853 (3608/4230) | 0.841 (58192/69220) |
| `raw_t10` | ep140 (chosen) | 0.782 (3566/4559) | 0.823 (61569/74798) | 0.768 (3503/4559) | 0.794 (59365/74798) |
| `a1_t10` | ep145 (chosen) | 0.791 (3591/4540) | 0.841 (62777/74658) | 0.804 (3652/4540) | 0.826 (61649/74658) |
| `a3_t10_c2` | ep130 (chosen) | 0.854 (3613/4230) | 0.859 (59458/69220) | 0.880 (3721/4230) | 0.859 (59447/69220) |
| `a3_t10_c2g` | ep130 (chosen) | 0.839 (3547/4230) | 0.855 (59202/69220) | 0.866 (3664/4230) | 0.852 (58974/69220) |

Own T_1: each chip's own T_1, hits pooled over chips. Each cell: recall (hit/counted).

## 3. `m3_t10` beside `a3_t10` and `raw_t10` at every kept epoch

Same set (T10), seed 0, steps, rates and recipe at every epoch; the input is the one thing that differs. Beside `a3_t10` over `a1_and_a3`, the region both have an input over; beside `raw_t10` over the raw region, the own region of both. Mean = mean chip recall at own T_1; pooled = recall at the split's T_1.

| Epoch | Chip passes | `m3_t10` mean a1_and_a3 | `a3_t10` mean a1_and_a3 | m3 - a3 | `m3_t10` mean raw region | `raw_t10` mean | m3 - raw | `m3_t10` pooled a1_and_a3 | `a3_t10` pooled a1_and_a3 | `m3_t10` pooled raw region | `raw_t10` pooled |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 9000 | 0.7385 | 0.7405 | -0.0021 | 0.7283 | 0.4810 | +0.2473 | 0.7467 | 0.7559 | 0.7408 | 0.4171 |
| 10 | 18000 | 0.7686 | 0.7644 | +0.0042 | 0.7571 | 0.5987 | +0.1584 | 0.7985 | 0.7757 | 0.7910 | 0.5325 |
| 15 | 27000 | 0.7828 | 0.7687 | +0.0141 | 0.7734 | 0.6272 | +0.1462 | 0.8247 | 0.7975 | 0.8184 | 0.5682 |
| 20 | 36000 | 0.7901 | 0.7733 | +0.0168 | 0.7775 | 0.6832 | +0.0942 | 0.8208 | 0.7935 | 0.8134 | 0.6116 |
| 25 | 45000 | 0.7973 | 0.7825 | +0.0148 | 0.7851 | 0.6946 | +0.0906 | 0.8380 | 0.7976 | 0.8318 | 0.6690 |
| 30 | 54000 | 0.8012 | 0.7820 | +0.0192 | 0.7901 | 0.7006 | +0.0895 | 0.8398 | 0.7994 | 0.8332 | 0.6637 |
| 35 | 63000 | 0.7926 | 0.8012 | -0.0086 | 0.7824 | 0.7224 | +0.0600 | 0.8315 | 0.8185 | 0.8251 | 0.7180 |
| 40 | 72000 | 0.8144 | 0.7961 | +0.0183 | 0.8040 | 0.7333 | +0.0707 | 0.8519 | 0.8193 | 0.8458 | 0.7262 |
| 45 | 81000 | 0.8184 | 0.7998 | +0.0187 | 0.8110 | 0.7386 | +0.0724 | 0.8646 | 0.8232 | 0.8574 | 0.7335 |
| 50 | 90000 | 0.8266 | 0.8068 | +0.0198 | 0.8182 | 0.7341 | +0.0841 | 0.8703 | 0.8274 | 0.8633 | 0.7405 |
| 55 | 99000 | 0.8313 | 0.8044 | +0.0269 | 0.8203 | 0.7572 | +0.0631 | 0.8765 | 0.8283 | 0.8693 | 0.7645 |
| 60 | 108000 | 0.8278 | 0.8066 | +0.0212 | 0.8178 | 0.7544 | +0.0634 | 0.8700 | 0.8333 | 0.8624 | 0.7657 |
| 65 | 117000 | 0.8184 | 0.7963 | +0.0221 | 0.8080 | 0.7460 | +0.0621 | 0.8595 | 0.8161 | 0.8512 | 0.7304 |
| 70 | 126000 | 0.8317 | 0.8094 | +0.0222 | 0.8210 | 0.7576 | +0.0634 | 0.8782 | 0.8360 | 0.8707 | 0.7642 |
| 75 | 135000 | 0.8385 | 0.8131 | +0.0254 | 0.8273 | 0.7628 | +0.0645 | 0.8838 | 0.8418 | 0.8773 | 0.7681 |
| 80 | 144000 | 0.8363 | 0.7951 | +0.0412 | 0.8275 | 0.7644 | +0.0631 | 0.8824 | 0.8141 | 0.8758 | 0.7746 |
| 85 | 153000 | 0.8364 | 0.8085 | +0.0279 | 0.8278 | 0.7653 | +0.0626 | 0.8829 | 0.8356 | 0.8760 | 0.7682 |
| 90 | 162000 | 0.8350 | 0.8124 | +0.0226 | 0.8247 | 0.7641 | +0.0606 | 0.8848 | 0.8355 | 0.8779 | 0.7834 |
| 95 | 171000 | 0.8370 | 0.8133 | +0.0237 | 0.8288 | 0.7690 | +0.0598 | 0.8837 | 0.8317 | 0.8771 | 0.7813 |
| 100 | 180000 | 0.8338 | 0.8144 | +0.0194 | 0.8273 | 0.7692 | +0.0582 | 0.8840 | 0.8410 | 0.8773 | 0.7777 |
| 105 | 189000 | 0.8351 | 0.8135 | +0.0216 | 0.8271 | 0.7716 | +0.0555 | 0.8855 | 0.8421 | 0.8790 | 0.7788 |
| 110 | 198000 | 0.8408 | 0.8132 | +0.0276 | 0.8318 | 0.7701 | +0.0617 | 0.8884 | 0.8401 | 0.8802 | 0.7866 |
| 115 | 207000 | 0.8396 | 0.8145 | +0.0251 | 0.8314 | 0.7715 | +0.0599 | 0.8860 | 0.8399 | 0.8799 | 0.7796 |
| 120 | 216000 | 0.8382 | 0.8162 | +0.0220 | 0.8296 | 0.7692 | +0.0604 | 0.8879 | 0.8441 | 0.8815 | 0.7805 |
| 125 | 225000 | 0.8391 | 0.8167 | +0.0224 | 0.8312 | 0.7705 | +0.0607 | 0.8874 | 0.8418 | 0.8810 | 0.7827 |
| 130 | 234000 | 0.8423 | 0.8176 | +0.0247 | 0.8331 | 0.7734 | +0.0596 | 0.8922 | 0.8401 | 0.8861 | 0.7876 |
| 135 | 243000 | 0.8417 | 0.8187 | +0.0230 | 0.8338 | 0.7722 | +0.0616 | 0.8901 | 0.8415 | 0.8839 | 0.7839 |
| 140 | 252000 | 0.8400 | 0.8154 | +0.0246 | 0.8319 | 0.7744 | +0.0575 | 0.8868 | 0.8402 | 0.8812 | 0.7922 |
| 145 | 261000 | 0.8430 | 0.8175 | +0.0254 | 0.8353 | 0.7728 | +0.0626 | 0.8922 | 0.8452 | 0.8859 | 0.7895 |
| 150 | 270000 | 0.8409 | 0.8161 | +0.0248 | 0.8330 | 0.7711 | +0.0620 | 0.8889 | 0.8410 | 0.8823 | 0.7902 |
| chosen (ep145, ep135, ep140) | - | 0.8430 | 0.8187 | +0.0243 | 0.8353 | 0.7744 | +0.0609 | 0.8922 | 0.8415 | 0.8859 | 0.7922 |

`m3_t10` reads above `a3_t10` (mean, `a1_and_a3`) at 28 of 30 kept epochs, by +0.0194 to +0.0279 over epochs 85 to 150; above `raw_t10` (mean, raw region) at 30 of 30, by +0.0555 to +0.0626 over epochs 85 to 150.

## 4. E10 (planning's expectation, spec_0005 section 26.4) and the means of logits

E10: `m3_t10` reads between 0.87 and 0.9 in pooled recall over `a1_and_a3`, above every single-input arm. Chosen `ep145`: **0.8922**, inside [0.87, 0.9]; above every single-input T10 arm's chosen weights (`a3_t10` 0.8415, `a3_t10_c2` 0.8602, `a3_t10_c2g` 0.8529, `raw_t10` 0.7977, `a1_t10` 0.8277). **E10 holds.**

Beside the means of logits over `a1_and_a3` (handoff_0028 section 5.5): mean of raw_t10 and a3_t10 0.8909 (`m3_t10` +0.0013); mean of raw_t10, a3_t10 and a1_t10 0.9019 (`m3_t10` -0.0097); mean of raw_t10, a3_t10_c2 and a1_t10 0.9052 (`m3_t10` -0.0130).

