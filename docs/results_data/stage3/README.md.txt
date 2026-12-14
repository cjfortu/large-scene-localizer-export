# Result files of Stage 3 on layered chips

The files below are copied unchanged, byte for byte, from the originating
project's record of each phase; a folder's name is the name of the record it
came from. Pages: `docs/segmenter.md`, `docs/results.md` ("Stage 3 on layered
chips", "What 'reproduced' can mean for Stage 3"), `docs/limitations.md`
("Stage 3's weak spots").

| File | What it holds | Cited by |
|---|---|---|
| `handoff_0019_ws6-p6-1_stage3-chip-code-and-references/pos_weight.json` | the class balance of the 1 800 T1 training masks, every voxel and over the A1 and A3 valid voxels; the `pos_weight` used | segmenter |
| `handoff_0019_ws6-p6-1_stage3-chip-code-and-references/d11.json` | two 300-step launches of the raw arm with the deterministic settings and one without: equal step losses, seconds a step, cost | segmenter, results |
| `handoff_0019_ws6-p6-1_stage3-chip-code-and-references/smoke.json` | 200-step smokes of the raw, A1 and A3 arms on a GB10: seconds a step, peak memory | segmenter |
| `handoff_0020_ws6-p6-2_plateau-runs-scored/summary_dev_references_raw_p_ep110_a3_p_ep070_lead.md` | development tables of the two T1 runs on the plateau schedule (`raw_p`, `a3_p`) beside the fixed rules | segmenter |
| `handoff_0023_ws6-p6-2b_t4-round-scored/first_report.md` | development tables of the T4 runs beside the T1 runs | segmenter |
| `handoff_0025_ws6-p6-2d_four-panel-and-thresholds/check_half.json` | voxel counts at probability 0.5, a CPU pass against the GB10 scorer's record, for five runs | results |
| `handoff_0029_ws6-p6-2e_m3-t10-close/report_first_report.md` | development tables of the T10 runs and of the first-cycle multi-input model `m3_t10` | segmenter, results, limitations |
| `handoff_0029_ws6-p6-2e_m3-t10-close/input_check_files_m3.md` | recall on the target-frames where A3 has no residual, `m3_t10` and `raw_t10` | segmenter |
| `handoff_0029_ws6-p6-2e_m3-t10-close/means_tables.md` | development figures of means of several models' logits | results, limitations |
| `handoff_0031_ws6-p6-2f_m3c2-close/dev_m3_t10_c2_choose.md` | every kept checkpoint of `m3_t10_c2` on the development chips and the choice of `ep135` | segmenter, limitations |
| `handoff_0031_ws6-p6-2f_m3c2-close/train_training_side.md` | training-chip against development-chip figures of the T10 runs and `m3_t10_c2` | segmenter, results, limitations |
| `handoff_0031_ws6-p6-2f_m3c2-close/voxel_tables.md` | voxel precision, recall and Dice at probability 0.5, at `T_1`, and at the threshold of best Dice | segmenter |
| `handoff_0033_ws6-p6-3_reserved-chips/tables_reserved.md` | every row and fixed rule on the reserved chips 2400 to 2999 at its frozen threshold, with the development figure in brackets | segmenter, results, limitations |
| `handoff_brief_0011_gate_step_determinism_probe/loss_by_step.csv` | step losses of four identical launches of the gate's model, two with the deterministic settings (`R3`, `R4`) | results |
| `handoff_brief_0018_ws6_result_figures/F1_development_by_input.csv` | data of `docs/figures/stage3_F1_development_by_input.png` | segmenter, results, limitations |
| `handoff_brief_0018_ws6_result_figures/F2_by_target_light.csv` | data of `docs/figures/stage3_F2_by_target_light.png` | segmenter, limitations |
| `handoff_brief_0018_ws6_result_figures/F4_recall_by_epoch.csv` | data of `docs/figures/stage3_F4_recall_by_epoch.png` | segmenter |
| `handoff_brief_0018_ws6_result_figures/F5_development_against_training.csv` | training against development mean chip recall, and A3's distance by training set | segmenter, limitations |
| `handoff_brief_0018_ws6_result_figures/F6_development_against_reserved.csv` | data of `docs/figures/stage3_F6_development_against_reserved.png` | segmenter, results |
| `handoff_brief_0018_ws6_result_figures/F10_target_light.csv` | data of `docs/figures/stage3_F10_target_light.png` | segmenter, results |
| `handoff_brief_0018_ws6_result_figures/summary_table.md` | the six runs and the mean of three: development, reserved and training-side figures and the cost rows | segmenter |

Files of the same records that do not pass the package's scrub stay in the
originating project, and the pages say so where they use a value from one:
`F3_recall_against_budget.csv`, `F7_cost.csv`, and `F9_what_the_chips_are.csv`
(the data of `stage3_F3`, the cost measurement, and `stage3_F9`), and the
comparison of the fixed rules' lines between two hosts.
