# Stage 3: the segmenter (`localizer.segmenter`)

A stage is one model or non-learned step of the detection cascade. Words this
page uses in a project sense (stage, chip, cell, front end, residual, target,
target-frame, followed target, T1, T4, T10, Block A and Block B, evaluation
region, target-present and target-absent, smoke test) are defined where first
used and collected in [the glossary](glossary.md).

> **No weights ship in this package.** Stage 3's weights are
> `segmenter_m3_t10_c2_ep135` (the checkpoint saved after interval 135 of its
> run, 30 375 optimizer steps, where an interval is 225 optimizer steps; every
> `epNNN` name of a T4 or T10 run on this page counts such intervals, while the
> T1 runs and the earlier `segmenter_volseg_ep19`, below, count true epochs of
> their trainers), by its manifest
> `checkpoints/segmenter_m3_t10_c2_ep135.json`. The manifest holds the weight
> file's sha256, the config it was trained from, the frozen threshold, and the
> validation and test figures; the `.pth` and `.safetensors` files
> themselves are not in the package. To use the model, either bring the weight
> file over and check it against the manifest's hash, or train your own with
> the commands under "Run it".
>
> **Stage 3 is not integrated.** Nothing in the pipeline calls it. It has been
> measured standalone, on 128 x 128 x 64 chips (crops of a scene, as in remote
> sensing) cut from the synthetic layered scenes, and not behind the Stage 1
> region-proposal model and the classifier. To run it there, the pipeline
> would have to hand it, for each chip, the raw chip and the front end's A1
> and A3 residuals with their valid masks (`docs/front_end.md`). The front end
> is the non-learned preprocessing that suppresses background before Stage 3
> and track-before-detect; a residual is its output, the input frames minus
> its prediction of the background, in read-noise sigma.

| Item | Value |
|---|---|
| Name | `segmenter_m3_t10_c2_ep135` (in the text below: M, the 5-channel early-fusion model) |
| Manifest | `checkpoints/segmenter_m3_t10_c2_ep135.json` |
| Weights (not shipped) | `segmenter_m3_t10_c2_ep135.pth`, 73 712 203 bytes, sha256 `ecb1eeaf4af43078b621e001eddb150acfd3319c5f09318b3f5a5f2817ef148e`; `.safetensors` copy, 73 673 516 bytes, sha256 `1061752ab32db4d73c655093cb83af34bcb45b27fe1f8ef390a78fca98d4e643`, equal tensor by tensor |
| Config | `configs/segmenter/chips_m3_t10_c2.yaml` |
| Build | `VolumetricUNet(32, in_channels=5)`, input configuration `raw_a3_a1` |
| Frozen threshold | logit 6.3 (the scorer's exact float `6.300000000000001`), one false positive per 16 chip-frames on the validation chips |
| Voxel threshold of best Dice | logit 6.4 |

Every number on this page is read from a file under
`docs/results_data/stage3/` (named under each table or in the sentence),
from a shipped manifest or config, or, where the file could not ship, the
page says the file is in the originating project. The validation chips
(the record's "development" chips, 0 to 599) selected the checkpoint and the
threshold, so a validation figure is not a test figure. The test chips (the
record's "reserved" chips, 2400 to 2999) were scored once with everything
frozen.

## What it is

A per-voxel detector of small moving targets (in this project a target is a
3D connected component of the ground-truth mask, which can hold more than one
mover; Stage 3's scorer counts each target of the scene record at its
recorded position instead; `docs/glossary.md`) in one 128 x 128 x 64 chip: 128
px square, 64 frames. The network is `VolumetricUNet(nfeats=32)` from
`src/localizer/segmenter/model.py`: a four-stage 3D U-Net (32 -> 256
channels) whose bottleneck is a 1x1x1 patch embedding to 512 channels and two
3D Swin transformer blocks (window `(2, 4, 4)`, 16 heads, the second
shifted), and a transposed-convolution decoder with skip connections. Only
the first convolution depends on the number of input channels. Input
`(B, C, 64, 128, 128)` float32, output `(B, 1, 64, 128, 128)` logits, one per
voxel.

**The input configurations.** An input configuration (the record's "arm") is
what the model is given. Every input configuration uses the same network,
optimizer, schedule, loss weight, split, and scorer, so a difference between
input configurations is a difference of input.

| Input configuration | Channels | Input, in this order | Where the loss runs |
|---|---|---|---|
| `raw` | 1 | the chip as the sensor delivered it, `(counts - m) / read_noise`, with `m` the median of the chip's own voxels; no clipping | every voxel |
| `a1` | 1 | the front end's A1 residual (artifact-corrected, registered, median over time), in read-noise sigma as stored, 0 where A1 has none | where A1 has a residual |
| `a3` | 1 | the A3 residual (artifact-corrected, registered, predictor on frames 1 and 2 away), as for A1 | where A3 has a residual |
| `raw_a3_a1` (M) | 5 | the raw chip; the A3 residual; the A1 residual; where A3 has a residual (1.0 or 0.0); where A1 has one | every voxel |
| `raw_a3` | 3 | the raw chip; the A3 residual; where A3 has one | every voxel (built and configured as `configs/segmenter/chips_m2_t10.yaml`; never trained) |

`localizer.segmenter.chip_data` builds every input configuration
(`LayeredChipDataset`, `arm_channels`). The read noise is the config's
`read_noise_counts` (16.0 for the synthetic sets). The residuals are made by
the front end on the whole 512x512 scene, given the scene's pointing path,
and cut at the chip's cell; the raw input uses no pointing path. The model is
given its channels and nothing else: no file name, label, pointing file, or
chip record. An early-fusion input configuration holds the raw chip at every
voxel, so it is trained over every voxel and scored over the raw input's
evaluation region (the "raw region"; an evaluation region is the set of
voxels a metric is computed over); the region where both residuals exist is
called `a1_and_a3`.

**What a detection is.** The scorer (`scripts/segmenter/score_chips.py`)
takes, in each frame, the local maxima of the logit within 2 px as candidate
detections (the record's "marks"); a candidate within 2.0 px of a target's
recorded position is on the target, and every other candidate is an
off-target candidate detection:
at or over the threshold, a false positive (the record's "off-target mark").
A visible target-frame (one ground-truth target in one frame, at the position
the scene record holds) is a true positive when a detection at or over the
threshold is on it. Candidate detections and target-frames within 12 px of the
scene's edge are not counted; a chip border inside the scene is. "Recall" on
this page is the share of counted visible target-frames detected.

## What it was trained on

**The data.** Chips of the synthetic layered scenes (`docs/data.md`), split
by scene index: validation chips 0 to 599 of `layered_v2_128x128x64`, used
to select the checkpoint and the threshold and never trained on; test chips
2400 to 2999, scored once; and three training sets.

| Set | Chips | What they are |
|---|---|---|
| T1 | 1 800 | chips 600 to 2399 of `layered_v2_128x128x64`: one 128 px cell of each scene |
| T4 | 11 625 | block A of `layered_v2_train_128x128x64` (`chip_index_A.csv`): cut from the same 1 800 scenes, every occupied cell and one empty cell of a scene with targets, one cell of a scene without |
| T10 | 31 001 | all of `layered_v2_train_128x128x64` (`chip_index.csv`): block A and block B, cut the same way from new scenes 3000 to 5999 |

![What the chips are: the training, validation and test chips by pointing mode, cloud layers and label, and the share of target-following present chips that hold the followed target](figures/stage3_F9_what_the_chips_are.png)

*The chips of T10, validation and test by mode, cloud-layer count and label,
and, right, the share of target-present (positive) chips of target-following
scenes (rate-tracked pointing; the record's "tracked") that hold the target
the line of sight follows (the followed target): 0.139 in T10
against 0.590 and 0.532 in the validation and test chips. Look at that right
panel. The figure's CSV is in the originating project, not in the package.*

**The recipe** (the training keys of `configs/segmenter/chips_m3_t10_c2.yaml`,
read by `localizer.segmenter.chip_train`; the file's other keys name the
input configuration, the datasets and the validation indices, the read
noise, the weights the run starts from (`init_weights`), the run's name, the
progress-line period, and the voxel probability threshold):

| Key | Value | Note |
|---|---|---|
| `nfeats` | 32 | the scorer builds `VolumetricUNet(32, ...)` and cannot load another width |
| optimizer | AdamW, `lr` 1e-3, `weight_decay` 1e-2 | |
| `schedule` | `exponential_anneal`, `lr_end` 1e-5 | exponential learning-rate decay: interval `e` (225 optimizer steps; see `train_order`) of `E = num_epochs` runs at `lr * (lr_end / lr) ** ((e - 1) / (E - 1))`; a function of the interval alone |
| `num_epochs` | 150 | also `E` of the exponential decay |
| `train_order`, `epoch_chips` | `permutation_stream`, 1800 | the trainer's epoch, called here an interval, is 1800 chips (225 steps of 8) whatever the set's size; 150 intervals are 33 750 optimizer steps and 270 000 training samples seen, 8.7 epochs of T10 |
| `batch_size`, `num_workers` | 8, 4 | |
| loss | `BCEWithLogits` with `pos_weight`, averaged over the voxels where the input configuration has an input | `masked_bce_with_logits` |
| `pos_weight` | 641.1464979984771 | measured on T1's masks, kept for T4 and T10 |
| `deterministic` | true | `cudnn.deterministic`, no `cudnn.benchmark`, `use_deterministic_algorithms(True, warn_only=True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| `seed` | 0 for a first run, 1 for a warm restart | |
| `checkpoint_every` | 5 | `epNNN.pth` every 5 intervals, `best_dev_micro_dice.pth`, and `last.pt` with the full resume state |

`pos_weight` is the class balance of the 1 800 T1 training masks,
target-absent chips included: 2 939 262 ground-truth voxels of 1 887 436 800, so
(1 887 436 800 - 2 939 262) / 2 939 262 = 641.146
(`docs/results_data/stage3/handoff_0019_ws6-p6-1_stage3-chip-code-and-references/pos_weight.json`,
`every_voxel`). Counted over the A1 and A3 valid voxels it reads 629.656 and
629.292 (same file), and those values were not used. The class balance of
T10 is 688.938 (the comment in `configs/segmenter/chips_m3_t10_c2.yaml`);
every T4 and T10 run kept 641.146 on purpose.

The deterministic settings were measured before any input configuration was
trained: two 300-step runs of the raw input configuration on one GB10 agreed
in every one of the 300 step losses to the float32 bit, and the settings cost
5.9 percent a step (1.601 s against 1.511 s at the defaults;
`.../handoff_0019_ws6-p6-1_stage3-chip-code-and-references/d11.json`,
`det_cost_fraction` 0.059161351954891916). In a 200-step smoke test (the real
command on a small input) on a GB10 the raw input configuration ran at 1.592 s
a step with a peak of 16.6 GiB of GPU memory (`.../smoke.json`).

**What each training set gave.** Macro-averaged recall over chips, each at
its per-chip threshold, and micro-averaged recall at the split-level
threshold (both defined under "How the threshold is set"), validation chips,
each run over its own evaluation region, at its selected checkpoint.

| Input | T1 (`ReduceLROnPlateau` schedule, 120 epochs) | T4 | T10 |
|---|---|---|---|
| raw | 0.693 / 0.731 (`raw_p` ep110) | 0.758 / 0.794 (`raw_t4`) | 0.7744 / 0.7922 (`raw_t10` ep140) |
| A3 | 0.773 / 0.819 (`a3_p` ep070) | 0.803 / 0.841 (`a3_t4` ep150) | 0.8184 / 0.8414 (`a3_t10` ep135) |
| A1 | no full run | 0.773 / 0.808 (`a1_t4` ep100) | 0.7846 / 0.8245 (`a1_t10` ep145) |
| raw + A3 + A1 | - | - | 0.8353 / 0.8859 (`m3_t10` ep145) |

*Sources, all under `docs/results_data/stage3/`: T1 from
`handoff_0020_ws6-p6-2_plateau-runs-scored/summary_dev_references_raw_p_ep110_a3_p_ep070_lead.md`
(rows `all_all`); T4 from `handoff_0023_ws6-p6-2b_t4-round-scored/first_report.md`
section 3; T10 from `handoff_0029_ws6-p6-2e_m3-t10-close/report_first_report.md`
("Chosen weights, each over its own counted region", the selected
checkpoints).*

The T1 runs used the older `ReduceLROnPlateau` schedule (rate halved when the
validation loss stalled) and stopped after 120 epochs, so the T1 column
differs in schedule as well as set. With exponential learning-rate decay and
150 intervals (33 750 optimizer steps), T4 lifted the
macro-averaged recall by 0.030 to 0.065 over T1, and T10 lifted it by a
further 0.012 to 0.016 over T4 on each input (differences of the table's
values). Micro-averaged, T10 read level with T4 for raw and A3 and 0.016
higher for A1. The larger sets also narrowed the generalization gap between the
training chips (600 to 2399) and the validation chips for A3: macro-averaged
chip recall, training minus validation, 0.130 for T1, 0.032 for T4, and 0.008
for T10
(`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F5_development_against_training.csv`,
panel `a3_by_set`, `gap_train_minus_dev`).

![Micro-averaged recall and macro-averaged chip recall of the four inputs on the validation chips, by cloud layers](figures/stage3_F1_development_by_input.png)

*The T10 models on the validation chips over `a1_and_a3`, the evaluation
region every input has; hatched bars are warm restarts. Look at the two-layer
subset, where the inputs part most: 0.652 (raw) to 0.812 (M), micro-averaged.
Data:
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F1_development_by_input.csv`.*

On T10 and over `a1_and_a3`, A3 reads 0.044 above raw in micro-averaged
recall (0.8415 against 0.7977) and the three inputs in one model read 0.892,
against 0.842 for A3 alone (`F1_development_by_input.csv`,
`recall_at_split_T1`, micro-averaged recall at the split-level threshold;
rows `all_all`). Where A3 has no residual (5 907 counted target-frames of the
raw region), the early-fusion model before its warm restart detects 0.836 of
them, against 0.726 for `raw_t10`, at each model's split-level threshold
(`handoff_0029_ws6-p6-2e_m3-t10-close/input_check_files_m3.md`).

**The warm restart.** A warm restart (the record's "second cycle") is 150
more intervals (33 750 optimizer steps) from the first run's last
weights (`ep150.pth`) with the exponential decay started again at 1e-3, seed
1, and a new optimizer: the config's `init_weights` names the file, and the
run record holds its path, size, and sha256. M is the checkpoint at interval
135 (30 375 optimizer steps) of the warm restart of `m3_t10`. Over
`a1_and_a3`, micro-averaged, the warm restart took A3 from 0.8415 to 0.8602
and the early-fusion model from 0.8922 to 0.9050, and macro-averaged chip
recall from 0.8187 to 0.8246 and from 0.8430 to 0.8579
(`F1_development_by_input.csv`). Most of the rise is in faint targets and
under cloud: for the early-fusion model, 0.166 to 0.215 under 2 sigma and
0.790 to 0.812 under two cloud layers
(`handoff_brief_0018_ws6_result_figures/F2_by_target_light.csv`,
`F1_development_by_input.csv`). A warm restart of A3 started at 1e-4 in
place of 1e-3 (`a3_t10_c2g`) read 0.8207 macro-averaged over its own evaluation region
against 0.8245 (`handoff_0029_ws6-p6-2e_m3-t10-close/report_first_report.md`).
The restart at 1e-3 costs some intervals: M opened at 0.8115 (interval 5),
under the first run's selected checkpoint at 0.8353, read 0.7187 at interval
20, one interval out of line, and read above 0.8353 from interval 55 on
(`handoff_0031_ws6-p6-2f_m3c2-close/dev_m3_t10_c2_choose.md`;
`handoff_0029_ws6-p6-2e_m3-t10-close/report_first_report.md` for 0.8353).

![Macro-averaged chip recall by interval for every T10 run and both warm restarts](figures/stage3_F4_recall_by_epoch.png)

*Macro-averaged recall over chips, each at its per-chip threshold, on the
validation chips at every saved checkpoint, `a1_and_a3`, against training
intervals of 225 optimizer steps (optimizer steps on the second axis); warm
restarts dashed, with hollow markers, from interval 150 (270 000 training
samples seen); rings at the selected checkpoints. Look at the drop after each restart and at how flat every curve
is over its last 60 intervals. The axis starts at 0.4. Data:
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F4_recall_by_epoch.csv`.*

**Checkpoint selection.** Every saved checkpoint of a run (30 numbered files
and `best_dev_micro_dice.pth`) is scored on the validation chips, and
`score_chips.py --choose` selects the one with the highest mean, over the
chips that hold a counted visible target-frame, of each chip's recall at its
own threshold (macro-averaged recall over chips); ties go to the higher
micro-averaged recall at the split-level threshold, then the higher
micro-Dice, then the later checkpoint. The validation loss does not select:
under a heavy `pos_weight` it bottoms early while recall keeps rising. For M,
`ep135` read 0.8499 against 0.8498 for `ep105`, and over intervals 85 to 150
the statistic lay between 0.8474 and 0.8499. The micro-averaged recall alone
would have selected `ep110` (0.9012), and the micro-Dice alone
`best_dev_micro_dice` (interval 54, 0.4606)
(`handoff_0031_ws6-p6-2f_m3c2-close/dev_m3_t10_c2_choose.md`). The selection
is a pick among near-equals.

**How the threshold is set, and frozen.** `T_1`, the operating threshold (not
the training set T1), is the logit at or above which a subset of chips makes
one false positive per 16 chip-frames. Sixteen 128 px cells tile a 512 px
scene, so this is one false positive per scene-frame of 512x512 in areal
density (`--frames-per-rate`, default 16; set it to the cells a scene of
another size tiles into). The split-level `T_1` is one threshold over all 600
validation chips, target-present and target-absent together; micro-averaged
recall at the split-level threshold (the record's "pooled recall") is recall
at it. A per-chip `T_1` rests on the chip's fifth-highest false-positive
candidate detection: it sits at the edge of the score bin just over that
candidate, so at most 4 in 64 frames lie at or over it, which is coarse;
macro-averaged recall over chips (the record's "mean chip recall") averages
each chip's recall at
its per-chip `T_1`. M's split-level `T_1` on the validation chips is 6.3 over
the raw region and over `a1_and_a3`. It is frozen as the scorer's exact
float, `6.300000000000001`, in the manifest
(`threshold.frozen_T1_logit_exact`), so a target-frame is compared with `>=`
exactly as on the validation chips. The threshold belongs to these weights;
other weights, even of the same run, need their own. On the test chips M's
own split-level `T_1` came out at 6.3 as well
(`docs/results_data/stage3/handoff_0033_ws6-p6-3_reserved-chips/tables_reserved.md`,
section 3).

The voxel threshold of best Dice, 6.4, lies 0.1 above `T_1`. At probability
0.5 (logit 0) M's voxel Dice is 0.405, and at logit 6.4 it is 0.910: the
weighted loss leaves many non-target voxels between logit 0 and 6, so a Dice
at 0.5 measures calibration, not segmentation
(`handoff_0031_ws6-p6-2f_m3c2-close/voxel_tables.md`).

![FROC curves of six runs: recall against false positives per 16 chip-frames on the validation chips](figures/stage3_F3_recall_against_budget.png)

*An FROC curve for each of the six runs on the validation chips (indices 0 to
599) over `a1_and_a3`: recall, micro-averaged over counted visible
target-frames, against false positives per 16 chip-frames (one 512x512
scene-frame) on a log axis, each point at the split-level threshold set for
that rate, from 1/64 to 16 false positives per 16 chip-frames; the dotted
line is the operating point, 1. Look at how far the warm restarts hold up at
low false-positive rates; at 1/64 per 16 chip-frames the threshold admits
about 37 false positives over the 600 chips, so that end is coarse. The
figure's CSV is in the originating project, not in the package.*

## What it has been measured to do, and on what

On validation chips 0 to 599, which selected the checkpoint and the
threshold, and on test chips 2400 to 2999, read once with weights, threshold,
and scorer frozen. Both are 600 chips, 450 with a target, cut from synthetic
layered scenes generated by one config. Raw region, M at its frozen `T_1` of
6.3; test first, validation in brackets.

| Subset | Recall | False positives per 16 chip-frames |
|---|---|---|
| All chips | **0.8984** (0.9011) | 0.944 (0.991) |
| No cloud | 0.9912 (0.9943) | 0.160 (0.157) |
| One cloud layer | 0.9181 (0.9243) | 0.698 (0.901) |
| Two cloud layers | 0.8246 (0.8066) | 1.583 (1.450) |
| Target-absent chips only | - | 0.402 (0.488) |

| By target peak signal (sigma) | < 2 | 2 to 4 | 4 to 8 | >= 8 |
|---|---|---|---|---|
| Recall | 0.208 (0.205) | 0.510 (0.463) | 0.892 (0.889) | 0.983 (0.986) |

*Source: `docs/results_data/stage3/handoff_0033_ws6-p6-3_reserved-chips/tables_reserved.md`,
section 1, rows `M | full` (the raw region).*

- Over `a1_and_a3`: 0.9022 (0.9050) at 0.905 (0.938) false positives per 16
  chip-frames.
- Followed targets (in target-following scenes): 0.892
  (0.928); every other target 0.899 (0.899).
- Macro-averaged recall over chips, each at its per-chip `T_1`: 0.8636
  (0.8499); under two layers 0.7558 (0.7298).
- Where A3 has no residual (6 487 counted target-frames on the test chips,
  5 907 on the validation chips): 0.855 (0.855).
- Voxel Dice inside the chip at the frozen threshold of best Dice, 6.4:
  0.9064 (0.9101), with 9.7 (12.7) false-positive voxels on a target-absent
  chip.

All from `tables_reserved.md`, sections 1, 2, 4, and 5. The micro-averaged
figure fell by 0.003 while three of four peak-signal bands read level or higher:
the test chips hold fewer bright target-frames (0.681 at 8 sigma or more
against 0.720) and fewer with no cloud
(`handoff_brief_0018_ws6_result_figures/F10_target_light.csv`).

**Beside the other models and the non-learned baselines**, test chips, each
at its own frozen threshold, raw region (a model trained on a residual input
over its own evaluation region).

| Row | Frozen `T_1` | Recall: all / 0 / 1 / 2 layers | False positives per 16 chip-frames |
|---|---|---|---|
| M (`m3_t10_c2` ep135) | 6.3 | 0.8984 / 0.9912 / 0.9181 / 0.8246 | 0.944 |
| S-A3 (`a3_t10_c2` ep130) | 7.1 | 0.8574 / 0.9733 / 0.8791 / 0.7690 | 0.992 |
| S-A1 (`a1_t10` ep145) | 7.1 | 0.8060 / 0.9704 / 0.8315 / 0.6885 | 0.748 |
| S-raw (`raw_t10` ep140) | 8.0 | 0.7757 / 0.9158 / 0.7960 / 0.6773 | 0.648 |
| E3 (ensemble of the three single-channel models by logit averaging) | -2.9 | 0.8912 / 0.9851 / 0.9132 / 0.8135 | 0.896 |
| Non-learned baselines R0, R1, R2, N on A1, N on A3 | 38.2 to 348.7 sigma | 0.0000 to 0.0001 | 0.378 to 0.920 |

*Source: `tables_reserved.md`, section 1, region `full`. The baselines are the
one-frame contrast baseline (R0), the median over time without and with
registration (R1, R2), and a matched filter on the A1 and A3 residuals (N);
their thresholds are set by the cloudy chips, so at one threshold over the
split they detect almost nothing. Section 2 of the same file gives their
macro-averaged recall over chips at per-chip `T_1`, up to 0.3282 for N on
A3.*

![Micro-averaged recall at the frozen threshold, validation against test chips, and the false positives it makes](figures/stage3_F6_development_against_reserved.png)

*Each row's micro-averaged recall over `a1_and_a3` at its frozen threshold,
light bars validation, solid bars test; right, the false positives it made.
Look at the right panel before comparing recalls: S-raw and S-A1 made 0.643
and 0.724 false positives per 16 chip-frames where their thresholds were set
for 1, so they were read at a stricter point than M. Data:
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F6_development_against_reserved.csv`.*

![Micro-averaged recall of the four inputs in four bands of the target's peak signal](figures/stage3_F2_by_target_light.png)

*Validation chips, `a1_and_a3`, recall at each model's split-level threshold
by the target's own peak signal in the frame. Look at the two faint bands: they
hold 0.046 and 0.062 of the target-frames, so the micro-averaged figure is
set mostly by the bright ones. Data:
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F2_by_target_light.csv`.*

![Counted visible target-frames by peak-signal band on the validation and test chips](figures/stage3_F10_target_light.png)

*How the two chip sets differ in the targets' peak signal, raw region. Look at the
two right-hand pairs: the test chips hold more target-frames at 4 to 8
sigma and fewer at 8 or more. Data:
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F10_target_light.csv`.*

**Training-set figure.** On chips 600 to 2399, which every T10 run trained
on, M's macro-averaged recall over chips at per-chip `T_1` is 0.875 against
0.850 on the validation chips, a generalization gap of 0.025; under two cloud layers
0.786 against 0.730, 0.056
(`docs/results_data/stage3/handoff_0031_ws6-p6-2f_m3c2-close/train_training_side.md`).

**Cost.** One measurement of each model, on synthetic tensors of the chip's
shape, so the forward times leave out loading a chip.

| | Single-channel model (1 channel) | M (5 channels) |
|---|---|---|
| Parameters (trainable) | 18 403 393 | 18 406 849 |
| Multiply-adds, one chip forward | 236.7 G | 240.4 G |
| One GB10, forward, s a chip, batch 1 / batch 8 | 0.0563 / 0.0564 | 0.0577 / 0.0561 |
| One GB10, training step of 8 chips, s | 1.55 | 1.56 |
| Development workstation CPU (8 performance cores), forward, s a chip | 1.195 | 0.944 |
| Training, s an interval (median of 150) | 402.5 to 404.4 | 417.6 (first run), 415.1 (warm restart) |
| Hours to the end of interval 150 on one GB10 | 17.01 to 17.10 | 17.73 (first run), 17.58 (warm restart) |

*Source: `docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/summary_table.md`
(rows `raw_t10`, `a1_t10`, `a3_t10`, `a3_t10_c2` for the single-channel
column). The timed values are medians of 25 repeats after 5 warm-ups. The
per-measurement file, `F7_cost.csv`, is in the originating project; it does
not pass the package's scrub. From it: the training step's peak memory on the
GB10 is 17 950 297 600 bytes (16.7 GiB) for M, and the front end that makes
A1 and A3 takes a median of 20.68 s a scene of 512x512x64 for one worker on
the development workstation's CPU.*

The single-channel model's CPU times spread widely (first and third
quartiles 0.951 and 1.828 s, `F7_cost.csv`), so the CPU row does not say M is
faster.

## What is known to be wrong with it

1. **It is not integrated.** No code path takes the classifier's accepted
   chips, or any chip of a 512x512 scene, through the front end and into M.
   Its numbers are for chips cut from synthetic layered scenes, one 128 px
   cell of a scene (`docs/data.md`).
2. **One run of every model, from one seed.** No experimental condition was
   run twice. The selected checkpoint is a pick among near-equals (0.8499
   against 0.8498), and no difference between two conditions on this page has
   been set against a repeated run with another seed.
3. **The validation chips flattered M by about 0.003** in micro-averaged
   recall; most of that is the test chips' different mix of peak signal and cloud.
4. **Two cloud layers and faint targets are where it misses.** 0.825 under
   two layers and 0.208 under 2 sigma on the test chips, with 1.583 false
   positives per 16 chip-frames under two layers against 0.160 with none.
5. **Followed targets read lower on the test chips** (0.892
   against 0.928 on the validation chips) while the others held at 0.899; T10
   holds few chips with such a target (0.139 of target-present chips of
   target-following scenes).
6. **The test chips have been used for this model.** A further selection of
   checkpoint, threshold, or design needs new scenes set aside unread.
7. **Synthetic only.** Target speeds up to 2.0 px a frame, one generator, one
   sensor model, 512x512 scenes of 64 frames. Nothing here says how M does on
   real backgrounds or faster targets.
8. **The scorer fixes the width.** `score_chips.py` builds `VolumetricUNet(32,
   ...)`; a wider model would train but not score without a change.

What each intervention gave, what was not tried, and the numbers behind items 3 to
5 are in `docs/limitations.md`, "Stage 3's weak spots"; the full tables are in
`docs/results.md`, "Stage 3 on layered chips".

## Run it

The commands below are the synthetic sets' defaults. For a provided scene set
(its own chip sets, read noise, split, and grid), `docs/external_scenes.md`
says which flags and keys change, and `docs/runbook.md` gives the steps with
the lines to expect. Roots resolve from `$LSL_DATA_ROOT` and `$LSL_RUNS_ROOT`
(or `--data-root`, `--runs-root`).

**1. The class balance.** Counts the ground-truth voxels of the training masks and
rewrites the marked `pos_weight` block of each config named:

```bash
python scripts/segmenter/pos_weight.py --indices 600-2399 \
    --chips layered_v2_128x128x64 --residuals layered_v2_residual_128x128x64 \
    --configs configs/segmenter/chips_raw.yaml configs/segmenter/chips_a1.yaml configs/segmenter/chips_a3.yaml \
    --out <run>/pos_weight.json
# a chip set with no residual chips (the raw input configuration alone):
python scripts/segmenter/pos_weight.py --indices <lo>-<hi> --chips <chip set> --no-residuals \
    --configs <your config> --out <run>/pos_weight.json
```

**2. Train.** One input configuration a run; the launcher writes
`run_record.json` (commit, `git status`, host, environment, config as
resolved, command line) before anything trains.

```bash
python scripts/segmenter/train_chips.py --config configs/segmenter/chips_m3_t10.yaml
python scripts/segmenter/train_chips.py --config configs/segmenter/chips_m3_t10.yaml --resume   # after a stop
# a smoke test: 200 steps and one validation pass
python scripts/segmenter/train_chips.py --config configs/segmenter/chips_m3_t10.yaml \
    --output-root <run>/smoke --probe-steps 200 --probe-dev-pass
```

Under exponential learning-rate decay `--num-epochs` is refused, since it
would change every interval's rate; change the config instead.

**3. Score.** First the non-learned baselines on the same chips, which also
write the evaluation regions every model run is scored over; then every saved
checkpoint of a run; then the checkpoint selection; then a summary.

```bash
python scripts/segmenter/score_chips.py --indices 0-599 --workers 8 --out-dir <run>/rules_dev
python scripts/segmenter/score_chips.py --checkpoints <arm run>/models/ep*.pth <arm run>/models/best_dev_micro_dice.pth \
    --arm raw_a3_a1 --name S3_m3_t10 --indices 0-599 --regions <run>/rules_dev/regions \
    --device cuda --workers 8 --loader-workers 4 --out-dir <run>/m3_t10_dev
python scripts/segmenter/score_chips.py --choose <run>/m3_t10_dev/ep* <run>/m3_t10_dev/best_dev_micro_dice \
    --indices 0-599 --out <run>/m3_t10_choose.json
python scripts/segmenter/score_chips.py --summarize <run>/rules_dev/per_chip.jsonl \
    <run>/m3_t10_dev/ep145/per_chip.jsonl --split development --out <run>/dev_summary.json
```

`--summarize` writes a JSON, a Markdown table beside it, and a `_lead.md`
with the mean and median over chips of recall at per-chip `T_1` first.
`--frames-per-rate` sets the chip-frames per unit of rate (default 16); keep
it equal to the cells a scene tiles into, so that `T_1` stays one false
positive per scene-frame.

**The test-set guard.** A chip whose index lies in `--reserved-range LO HI`
(half-open, default `2400 3000`) is refused unless `--reserved-once` is given.
Pass your own split's test range on another set. Give `--reserved-once`
for the one scoring of the test chips, after the weights and the
threshold are frozen, and not before.

```bash
# the baselines first, for the regions, then the frozen model; both runs need --reserved-once
python scripts/segmenter/score_chips.py --indices 2400-2999 --reserved-once --workers 8 \
    --out-dir <run>/rules_reserved
python scripts/segmenter/score_chips.py --checkpoint <frozen weights> --arm raw_a3_a1 \
    --indices 2400-2999 --reserved-range 2400 3000 --reserved-once \
    --regions <run>/rules_reserved/regions --out-dir <run>/m_reserved
```

### How to run a warm restart from one's own first-run weights with a copied config

A shipped config is never edited: it is the record of a run. Copy it to a new
name and change the copy.

1. Copy the warm-restart config of the same input configuration, which
   already carries the keys, to a new name:

   ```bash
   cp configs/segmenter/chips_m3_t10_c2.yaml configs/segmenter/chips_<my_run>_c2.yaml
   ```

2. In the copy, set:
   - `init_weights:` the first run's last numbered weights, relative to the
     runs root, e.g. `<my first run>/models/ep150.pth` (the last interval's
     weights, not the selected checkpoint, so the warm restart continues where the
     first run ended);
   - `run_name:` a new folder, e.g. `<my first run>_c2`;
   - `seed: 1`, so the stream does not walk the first run's order again;
   - `pos_weight`, `read_noise_counts`, the data keys, and `arm` equal to the
     first run's.
   Leave `lr: 1.0e-3`, `lr_end: 1.0e-5`, `schedule: exponential_anneal`, and
   `num_epochs: 150`: the exponential decay restarts at 1e-3 in the warm
   restart's interval 1. A restart at 1e-4 read 0.004 lower on A3.
3. Launch it as any run:

   ```bash
   python scripts/segmenter/train_chips.py --config configs/segmenter/chips_<my_run>_c2.yaml
   ```

   The trainer loads the file's tensors (every key and shape must match the
   input configuration's network) before the first step and builds a new
   optimizer. A missing file stops the run; it never falls back to random
   weights. The run record holds the file's path, size, and sha256: check it
   against your first run's `ep150.pth`. A `--resume` of the warm restart is
   refused if `init_weights` changed.
4. Score every saved checkpoint of the warm restart, select one, and set a new
   `T_1` from the selected checkpoint, as in step 3. In the warm restarts on
   record that restarted at 1e-3, the macro-averaged chip recall fell over the
   first 15 to 20 intervals and came back.

### Load the weights in Python

With the weight file in `checkpoints/` (it is not in the package):

```python
from localizer.common.checkpoint_io import load_weights
from localizer.segmenter.model import VolumetricUNet
m = load_weights(VolumetricUNet(32, in_channels=5),
                 "checkpoints/segmenter_m3_t10_c2_ep135.safetensors").eval()
```

The input must be the five channels of `raw_a3_a1` in the order above, built
by `localizer.segmenter.chip_data`; a voxel is a detection at a local maximum
at or over logit 6.300000000000001.

## The earlier standalone segmenter (`segmenter_volseg_ep19`)

Before the layered chips, Stage 3 was `segmenter_volseg_ep19`: the same
network with one input channel, trained on the first 2 500 scenes of the swarm
set `swarm_128x128x64` (whole 128x128 scenes, inputs divided by 255), with
`configs/segmenter/default.yaml` and `localizer.segmenter.train`. Its
checkpoint was selected by the lowest validation loss, at epoch 19, and scores
validation Dice 0.3909 on 250 scenes (`checkpoints/segmenter_volseg_ep19.json`,
`val_metrics.at_checkpoint_epoch_19`). That number is true of that checkpoint
and was reproduced on an x86-64 GPU with
`scripts/segmenter/evaluate.py --config configs/segmenter/default.yaml
--checkpoint segmenter_volseg_ep19.safetensors`. The 0.8985 sometimes quoted
for it is the epoch-150 validation Dice from the training log, a trajectory
value: no weights of epoch 150 were saved. It is not what Stage 3 uses, its
manifest and config stay for the record, and its Dice is not comparable with
the recall figures above (another dataset, another metric).
