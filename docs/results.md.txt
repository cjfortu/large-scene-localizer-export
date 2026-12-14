# Results: what has been measured, on what, and how far to trust it

> **This package ships no trained weights.** The numbers below were
> measured with the weights described by `checkpoints/<name>.json`, which are
> not included. They are the targets for a retrain (`README.md`, "Day one: Stage 3",
> and `README.md`, "Day one: Stage 1 and the classifier"). Section 7 gives the
> tolerances for Stage 1 and the classifier, and says what "reproduced" can mean
> for Stage 3.

**What this is.** Every measured number for the shipped models, with its
caveats and its source. Numbers come from result files written by the scripts
in this repository; each section names the file in an HTML comment. "Original"
means measured in the originating environment (aarch64, torch nightly);
"x86" means re-measured on Linux x86-64 with the shipped Tier 1 environment.
Words this page uses in a project sense (stage, cell, chip, front end,
residual, target and group, target-frame, followed target, T1, T4, and T10,
the raw region and `a1_and_a3`, target-present and target-absent, smoke test,
strict and track-aware) are defined where first used or in
[the glossary](glossary.md).

**State in one sentence.** Stage 1 (the region-proposal model; the record's
"gate") -> classifier is measured end to end on 512x512 synthetic swarm
scenes (sections 1 to 6); the front end, track-before-detect, and Stage 3
are measured on the synthetic layered scenes (sections 8 to 10); Stage 3 is
the 5-channel early-fusion model `segmenter_m3_t10_c2_ep135`, scored on
chips and not integrated behind Stage 1 and the classifier.

**Where each number's file is.** Sections 1 to 7 were measured before the
result files of a measurement were kept beside it: their source files are in
the originating project and not in this package, and each section names them
in an HTML comment. Sections 8 to 10 name, beside each number or under each
table, its file under `docs/results_data/`, copied unchanged from the
originating project's record, or say that the file is in the originating
project where it could not ship.

## Caveats that bound the numbers of sections 1 to 6

1. **512² only.** All system numbers are on the 300-scene val split of
   `multi_target_swarm_512x512x64` (218 target-present, 82 target-absent
   scenes). 1024² end to end is unmeasured.
2. **"Target" = connected-component group, not mover.** A target is a 3D
   6-connected component of the ground-truth mask; crossing or touching tracks merge,
   so a group can hold several movers and be "detected" via one of them.
   Per-mover recall is unmeasured and could be lower.
3. **0.949 is at the line, not past it.** The centroid-chip rule, tighter than the any-chip
   rule, gives 0.917. Margin is thin even per group.
4. **87% of the remaining false negatives are at the classifier**, which
   predicts negative on true-target chips. It was trained on whole 128² scenes and is evaluated on 128² crops
   of 512² scenes. This distribution mismatch is load-bearing: the near-zero
   false-detection rate and the missed targets are two faces of the same
   conservative shift, and a retrain on deployment-style crops would move
   both. The current operating point is not the system's ceiling.
5. **Stage 1's high false-positive rate is absorbed by the classifier.**
   Stage 1 predicts positive about 40% of cells on the average target-absent scene,
   but the classifier rejects 98.8% of Stage 1's non-target chips, giving
   about zero false detections per scene. Stage 1 precision matters little to
   the system *today*; it would
   matter if the classifier changed.
6. **Synthetic, abstract data only.** No real imagery has been evaluated.

## 1. System: Stage 1 -> classifier (512²)

| Measure | Stage 1 model A (shipped) | Stage 1 model B1 (EMA variant, not shipped; for context) |
|---|---|---|
| Group-level recall, any-chip rule | **0.9486** (3930 / 4143) | 0.9124 (3780 / 4143) |
| Group-level recall, centroid-chip rule | 0.9172 (3800 / 4143) | 0.8767 |
| Missed groups | 213 | 363 |
| ... missed at Stage 1 (no chip of the group proposed) | 27 (12.7% of false negatives; 0.65% of groups) | 167 (46%) |
| ... missed at the classifier (predicted negative) | 186 (87.3% of false negatives) | 196 (54%) |
| False detections per absent scene, mean / p95 / max | 0.00 / 0 / 0 | 0.00 / 0 / 0 |
| False detections per present scene, mean / p95 / max | 0.08 / 1 / 2 | 0.15 / 1 / 3 |
| Stage 1 proposals per scene (of 16 chips), absent / present mean | 7.04 / 10.96 | n/a |
| Classifier specificity on Stage 1 non-target proposals | 0.988 (1531 chips) | 0.978 |
| End-to-end chip-level recall (target-occupied chips detected) | 0.7147 (1047 / 1465) | 0.6867 |

The chip-level 0.715 is lower than per-target recall because many target
groups only graze a chip; a group counts as detected if any of its chips is
detected. Of A's 213 missed groups, 168 occupy a single chip, consistent with
small off-centre targets in a crop being the classifier's failure mode.

<!-- Sources: originating run artifacts analysis/stage1_v0_10_percell/
per_target_recall.json results.{A,B1} (per_target_recall 0.94859 / 0.91238,
caught 3930 / 3780, lenient 0.91721 / 0.87666, lenient_centroid_caught 3800,
lost 213 / 363, gate_miss 27 / 167, stage2_reject 186 / 196,
gate_miss_pct_of_loss 0.12676, stage2_reject_pct_of_loss 0.87324,
footprint_lost.1chip 168) and stage2_system_eval.json results.{A,B1}
(system_recall 0.71468 / 0.68669, target_chips 1047/1465,
fp_per_scene_absent, fp_per_scene_present, gate_proposals_per_scene_*,
stage2_specificity_on_gate_hardnegs 0.98824 / 0.97772,
gate_hardneg_chips_total 1531). -->

## 2. Stage 1 alone (512², per cell)

8 x 8 grid of 64 x 64 px cells, time-collapsed, threshold 0.5, k = 1 (a cell
is predicted positive if any Stage 1 voxel in it is positive):

| Stage 1 model | per-cell recall | per-cell miss | absent scenes: cells predicted positive, mean / p50 / p95 | scene-level recall |
|---|---|---|---|---|
| **A, epoch 42 (shipped)** | 0.9485 | 5.2% | 40.2% / 0% / 100% | 1.000 |
| B1 (EMA), epoch 33 | 0.8489 | 15.1% | 31.7% / 0% / 93.8% | 0.995 |
| B2 (EMA + scheduler factor 0.25), epoch 33 | 0.7594 | 24.1% | 23.9% / 0% / 92.0% | 0.968 |

Sweeps over k = 2, 4, 8 and the false-positive cells per target-present scene are in
`docs/gate.md`. Weight EMA (B1) and weight EMA with the scheduler cutting the
learning rate by a factor of 0.25 at each reduction where A and B1 use 0.5
(B2; the v0.10 spec's "LR floor", with `min_lr` at 0)
buy fewer false positives at the cost of recall; at the system level, where the classifier absorbs false positives, the
lowest-miss Stage 1 model (A) wins.

<!-- Sources: analysis/stage1_v0_10_percell/rescore.json
results.{A,B1,B2}.per_k["1"] (per_cell_recall_strict 0.94850 / 0.84893 /
0.75937; absent_cells_flagged_rate64 mean 0.40244 / 0.31669 / 0.23895,
p50 0, p95 1.0 / 0.9375 / 0.9203; gate_epoch 42 / 33 / 33; caught_rate 1.0 / 0.99541 / 0.96789). -->

## 3. Classifier alone (128² scenes, its own val split)

| N | TP | TN | FP | FN | specificity | sensitivity | accuracy |
|---|---|---|---|---|---|---|---|
| 3000 (1500 / 1500) | 1494 | 1498 | 2 | 6 | 0.9987 | 0.9960 | 0.9973 |

<!-- Source: checkpoints/classifier_baseline_30k_ep64.json
val_metrics.specificity_eval and reproduced_on_x86.specificity_eval. -->

## 4. The earlier standalone segmenter (128x128 swarm scenes, its own val split)

These are the numbers of `segmenter_volseg_ep19`, a single-channel segmenter
trained on the swarm scenes before Stage 3 moved to layered chips. It is kept
and is not what Stage 3 uses; Stage 3 is section 10.

| Weights | N | val loss | val Dice | val IoU |
|---|---|---|---|---|
| epoch 19 (manifest `segmenter_volseg_ep19`; best val loss) | 250 | 0.0339 | **0.391** | 0.318 |
| epoch 150 (training log only; weights never saved) | 250 | 0.0892 | 0.8985 | 0.8403 |

Dice is the mean per-sample Dice at threshold 0.5; target-absent samples
score 1 for an empty prediction and about 0 otherwise. The epoch-150 row's
weights were never saved, so no file scores 0.8985. See
`docs/segmenter.md`, last section.

<!-- Source: checkpoints/segmenter_volseg_ep19.json val_metrics and
reproduced_on_x86. -->

## 5. Stage 1 precision levers tried at 512² (closed)

A controlled ladder of cheap levers against goals of per-cell miss < 1% and
absent-cell false-positive rate < 25% (8 x 8 grid, k = 1). None reached both.

| Run | Lever (cumulative) | Checkpoint scored | per-cell miss | absent cells predicted positive, mean | p95 |
|---|---|---|---|---|---|
| A (shipped) | none (stride-2 stem, zero padding) | Stage 1 epoch 42 | 5.2% | 40.2% | 100% |
| L0 | none; same config as A | Stage 1 epoch 34 | 28.4% | 15.3% | 98.4% |
| L1 | replicate padding | Stage 1 epoch 47 | 10.2% | 41.2% | 100% |
| L2 | + stride-1 stem | early peak, epoch 1 | 2.2% | 41.5% | 100% |
| L3 | + cell-focal loss (max-pool cells) | early peak, epoch 3 | 14.9% | 15.4% | 81.3% |

Findings: replicate padding does not remove the high false-positive rate on
the perimeter; the stride-1 stem collapses after about epoch 3 and never
yields a qualifying Stage 1 checkpoint (L2 and L3 are scored at their early peaks); the cell-focal
loss (L3, `configs/gate/ladder_L3.yaml`) gives the best-balanced point and is
the recipe named for the next decoder round; L0 and A share a config and
converged to two distinct solutions (both runs used seed 0; two identical
runs first differ in the step-1 backward pass, section 7.2; how often each
solution is reached has not been measured). Caveat: L2 trained without the
fused `causal_conv1d` kernel (non-fused convolution path), unlike the other
runs.

<!-- Sources: analysis/stage1_gate_ladder_512/rescore_L0_L1_border.json
results.{L0,L1}.per_k["1"] (per_cell_recall_strict 0.71617 / 0.89814;
absent_cells_flagged_rate64 mean 0.15282 / 0.41159, p95 0.98359 / 1.0) and
rescore_L2_L3_early.json results.{L2,L3}.per_k["1"] (0.97768 / 0.85150;
mean 0.41502 / 0.15415; p95 1.0 / 0.8125); epochs and the collapse finding:
the ladder results record (originating repository), sections 2 and 4.
NOTE: that record's table gives L3 p95 as 40.3%; the JSON gives 0.8125, used here. -->

## 6. GPU memory and wall time

| Workload | Peak allocated GPU memory | Where measured |
|---|---|---|
| Stage 1 A recipe (stride-2 stem), train, 512², batch 1, fp32 | 8.05 GiB | original training run |
| Stage 1 L1 recipe (stride-2 stem, replicate padding), train, 512² | 8.85 GiB | ladder preflight |
| Stage 1 L2 recipe (stride-1 stem), train, 512² | 38.4 GiB | ladder preflight |
| Stage 1 L3 recipe (stride-1 stem, cell-focal), train, 512² | 34.6 GiB | ladder preflight |
| Stage 1, stride-2 stem, train, 1024², batch 1 | 31.8 GiB | 1024² measurement |
| Stage 1, stride-1 stem, train, 1024², batch 1 | about 111.6 GiB, out of memory on a 128 GB unified-memory GPU | 1024² measurement |

These are PyTorch `max_memory_allocated` peaks; the process footprint
(context, allocator cache, kernel workspaces) is higher and was not
captured. The two 1024² shape tests in the suite (forward + backward of the
shipped architecture at 1024²) run out of memory on the 24 GB GPU used here
(NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU, a laptop part).

Wall time, Stage 1 per-cell rescore of 300 val scenes on that laptop Blackwell
GPU (RTX PRO 5000, 24 GB, x86 host): 43 s with the fused kernels, 81 s with the pure-PyTorch reference.
One training epoch of the shipped Stage 1 recipe at 512² on that GPU with the
fused kernels: 1,478 s (0.393 s per batch, peak 8.05 GiB). Training with
the reference does not fit 24 GB (it needs 33.4 GiB, measured on a GB10,
where it ran 3.4x slower per batch than the `mamba_ssm` path); details in
`docs/environment.md`.
Original 50-epoch Stage 1 training at 512² was budgeted at about 32 h per
run on the development GPUs.

<!-- Sources: 8.05 GiB: checkpoints/gate_A_stem2_bs1_ep42.json
peak_vram_bytes 8648129536; ladder: analysis/stage1_gate_ladder_512/
preflight_L1.json vram_peak_gib 8.849, preflight_L2.json 38.402,
preflight_L3.json 34.574 (the L1 preflight is stride-2, see the ladder
record: "VRAM 8.9/38.4/34.6 GiB" for L1/L2/L3); 1024²: originating repo
documents/notes/v0_7_step11_measurement.md ("Peak alloc (real data) 31.82 GiB";
"~111.61 GiB (OOM at 121.69 GiB total)"); 1024² tests OOM and rescore
walls: validation record sections 1 and 2; 32 h: ladder record section 5
("L0/L1 32 h"). -->

## 7. Reproduction on x86-64, and what "reproduced" can mean

### 7.1 Stage 1, the classifier, and the earlier segmenter on x86-64 (the shipped Tier 1 environment)

Linux x86-64, NVIDIA RTX PRO 5000 Blackwell laptop GPU (24 GB), driver
595.84, Python 3.11.18, torch 2.12.0+cu130, `mamba_ssm 2.3.2.post1`,
`causal_conv1d 1.6.2.post1`, numpy 2.4.6. The fused-kernel column was first
measured with CUDA 12.8 builds of the two extensions, then re-run with CUDA
13.0 builds compiled from the same pinned PyPI sdists that Tier 1 compiles
from source (tests, Stage 1 per-cell table, system and per-target recall):
identical on every field. The shipped `.safetensors` weights hold the same
tensors bit for bit as the PyTorch files these numbers were first measured
with, and loaded from the `.safetensors` files the Stage 1 per-cell table,
system and per-target recall are again identical on every field.

| Check | Original | x86, fused kernels | x86, pure-PyTorch reference |
|---|---|---|---|
| Stage 1 per-cell table, all k | as section 2 | identical | identical |
| System, every field of section 1 for Stage 1 model A | as section 1 | identical | (not run) |
| Classifier confusion counts (canonical data) | 1494 / 1498 / 2 / 6 | identical | n/a (no Mamba) |
| Earlier standalone segmenter, epoch-19 val loss / Dice / IoU | 0.0339 / 0.3909 / 0.3183 | identical | n/a (no Mamba) |
| 512² data, batch 0 regenerated | aarch64 bytes | 100 / 100 files identical | n/a |
| Test suite | | 246 passed, 2 skipped (the 1024² tests) | |

Voxel level: the two Mamba backends differ slightly (max |logit diff| 0.18
against logits up to about 1795; 216 of 15.7 M voxels flip at 0.5 over 30
scenes), with no change to any cell, chip or group decision. Mamba reference
vs fused kernel on random inputs: max abs difference 1.2e-7 (fp32).

**Tolerances.** On this platform expect exact equality. Elsewhere, treat
anything outside the following as a regression or a data-identity problem
(check dataset hashes first):

| Quantity | Tolerance (absolute) |
|---|---|
| Stage 1 per-cell recall (any k), scene-level recall | 0.005 |
| Stage 1 absent-cell false-positive rate (mean) | 0.0125 (one absent scene flipping between 0 and 64 cells) |
| Group-level recall, end-to-end chip-level recall | 0.005 |
| False detections per scene | 0.05 |
| Classifier TP / TN / FP / FN on canonical data | 3 each |
| Segmenter val Dice / IoU | 0.005 |
| Mamba reference vs fused kernel, unit test | 1e-4 |

<!-- Sources: originating repo documents/notes/validation_2026_11_05_export.md
sections 0-8 (environment, "241 passed, 2 skipped", per_k equality on both
backends, gate_logit_diff "overall max_abs 0.1844 total flips 216", parity
"1.192e-07", "identical=100 differ=0 missing=0", tolerance table section 8);
the reproduced_on_x86 blocks of the three checkpoint manifests; the re-run
with the rebuilt wheels: validation record section 9b and the Stage 1 manifest's
reproduced_on_x86.recheck_rebuilt_wheels. The system
evaluation was run on the fused-kernel backend only. -->

### 7.2 What "reproduced" can mean for Stage 3

**Every Stage 3 model was one run, so no tolerance between repeated runs is
on record.** No input configuration was trained twice, from the same config
or another seed. A retrain from a shipped config on another machine has
nothing to be held to but the single figures above, and no difference
between two models on this page has been set against a repeated run with
another seed.

**Training on these GPUs is not bit-reproducible in general.** For the
Stage 1 model, which holds Mamba blocks, two identical runs on one GB10
started from the same weights and took the same batches, gave the same
step-1 loss, and first differed in the step-1 backward pass, with or without
torch's deterministic settings: the losses of the two runs with the
settings on first differ at step 2 and drift apart from there
(`docs/results_data/stage3/handoff_brief_0011_gate_step_determinism_probe/loss_by_step.csv`,
columns `R3` and `R4`, `absdiff_R3_R4`). The Stage 3 network has no Mamba
block, and every Stage 3 run trained with the deterministic settings on
(`deterministic: true` in `configs/segmenter/chips_*.yaml`). Under them, two
300-step runs of the raw input configuration on one GB10 agreed in 300 of 300 step
losses to the float32 bit, at a cost of 5.9 percent a step
(`docs/results_data/stage3/handoff_0019_ws6-p6-1_stage3-chip-code-and-references/d11.json`).
That was measured for the raw input configuration on one host, for 300 steps;
runs on two hosts, and full runs of 150 intervals of 225 optimizer steps
(33 750 steps; the trainer calls an interval an epoch), were not compared.

**Scoring agrees between hosts within rounding, not bit for bit.** The same
weights scored on a GB10 (TF32 convolutions) and on the development
workstation's CPU (FP32) give logits that differ in the last digits, so
counts at a threshold can differ by a voxel or a detection where a value
sits on the edge:

- The voxel-level scoring pass of the T1 and T4 runs on the CPU against the GB10's record:
  for `raw_p`, 811 211 false-positive voxels at probability 0.5 over the 600
  validation chips against 811 330 recorded, with true positives within 1,
  and the weights still identified as the right file among every saved
  checkpoint; every run passed the rule written before the voxel-level scoring pass
  (`docs/results_data/stage3/handoff_0025_ws6-p6-2d_four-panel-and-thresholds/check_half.json`,
  `runs.raw_p.c3.pass_counts` and `scorer_counts`).
- M itself, reloaded from its promoted file and scored on the CPU on
  validation chips 0 to 7: no chip's line equal to the GB10's; every
  target-frame logit within 0.1 (largest difference 0.0059); some
  candidate-detection histograms differing at logits of 3.4 or under, 2.9
  below the frozen `T_1` (the operating threshold at 1 false positive per
  scene-frame); true positives and false positives at the frozen `T_1` equal
  on all 8 chips
  (`checkpoints/segmenter_m3_t10_c2_ep135.json`, `reproduced_on_x86.status`).
- The non-learned baselines' lines, scored on a GB10 node's CPU (aarch64) and on the
  development workstation (x86-64), were equal in every scored quantity; one
  diagnostic of R2 differed by at most 1.5e-12 relative. The file of that
  comparison is in the originating project; it does not pass the package's
  scrub.

An exact match of the per-chip lines is therefore not to be expected
across devices. Whether a full rescore of M on another device gives the
micro-averaged figures above to the last printed digit was not measured; the 8-chip
check is the evidence there is.

## 8. Front end

What it is and how it is scored: `docs/front_end.md`. Scenes are `layered_v2_512x512x64`
(`docs/data.md`); every method variant runs with the pointing path in front. A scene's
per-scene T_1 is the score at which that scene has one false positive a frame; recall is of
its counted visible target-frames (a target-frame is one ground-truth target in one frame;
counted visible ones are visible and 12 px or more from the scene's edge) at that score.
Per-scene medians, test scenes 600 to 2999 (the record's "held-out" scenes: the front end
is non-learned and was scored on them once), scored once with the code frozen:

| Mode, cloud layers | Scenes | Alignment within 0.1 px / over 1 px | Best method variant | Median per-scene T_1, sigma | Median recall at per-scene T_1 | Baseline R2 (median over time): median per-scene T_1 |
|---|---|---|---|---|---|---|
| ground-stabilized, 0 | 299 | 299 / 0 | A1 | 4.5 | 0.997 | 20.7 |
| ground-stabilized, 1 | 684 | 572 / 17 | A3 | 6.6 | 0.341 | 173.4 |
| ground-stabilized, 2 | 644 | 426 / 45 | A3 | 8.9 | 0.107 | 261.2 |
| target-following, 0 | 171 | 171 / 0 | A1 | 4.5 | 0.997 | 36.3 |
| target-following, 1 | 316 | 281 / 13 | A3 | 6.0 | 0.375 | 177.2 |
| target-following, 2 | 286 | 213 / 25 | A3 | 8.8 | 0.080 | 253.5 |

File: `docs/results_data/front_end/handoff_0012_ws3-p3-4_residual-sets/tables.md` (the
three per-layer tables and the alignment table).

- **Validation scenes 0 to 599 read the same**: A1 4.5 and 0.997 with no cloud; A3 6.4
  and 6.0 with one layer (recall 0.326 and 0.395), 10.5 and 8.0 with two (0.069 and 0.116),
  ground-stabilized and target-following (same file, last column).
- **At one threshold for a subset** the worst scenes set it: A3 with one layer,
  ground-stabilized, has a subset-level T_1 of 23.2 sigma and recall 0.017 there (same file).
- **Without the pointing path**, the alignment was over 1 px on 126 of the 202
  target-following validation scenes, against 4 with it (18 of 44, 40 of 73 and 68 of 85 with 0, 1 and 2
  cloud layers, against 0, 1 and 3;
  `docs/results_data/front_end/handoff_0011_ws3-p3-3_front-end-on-tracked-scenes/tables.md`,
  alignment table).
- **A3's signal retention**: 0.259 to 0.383 of its rendered signal by subset, and 0.107 to 0.128 for
  targets slower than 0.5 px/frame, against 0.960 to 0.983 for A1 (validation scenes 0 to
  119; `docs/results_data/front_end/handoff_0012_ws3-p3-4_residual-sets/tables.md`, "Kept").
- **The followed target** (in a target-following scene, the target the line of sight
  follows) is detected as the others are: A3 micro-averaged recall 0.625 against 0.618 with
  no cloud, 0.385 against 0.369 with one layer, 0.140 against 0.144 with two (test scenes
  600 to 2999, same file).
- **Refused scenes**: on a 512 x 512 x 64 stand-in with targets at 8.0 to 10.0 px/frame, the
  checker named 6 of the 8 target-following scenes as sharing too little ground for the front end; on a
  512 x 512 x 96 stand-in at 3.0 to 5.0 px/frame, 1 of 8
  (`docs/results_data/front_end/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/`,
  `checker/*.txt`, `make_*/stand_in_summary.json`, `walk_*/front_end.jsonl`).

Cost, validation scenes, one core a scene at 8 workers, medians: the front end with
alignment from pointing data 28.87 s ground-stabilized and 24.19 s target-following
(`docs/results_data/front_end/handoff_0011_ws3-p3-3_front-end-on-tracked-scenes/tables.md`).

## 9. Track-before-detect

What it is and how it is scored: `docs/track_integration.md`. It sums the front end's A1 or
A3 score, selected per scene by the per-scene input-selection rule, along paths over the
ground. Stage 3 does not use it. Test scenes 2400 to 2999 (the record's "reserved" scenes),
scored once with the code frozen; track-aware matching (of the two ways its detections are
matched to ground truth, strict and track-aware, strict counts every detection off a target as a
false positive and track-aware sets apart detections beside a track and counts them as
neither true nor false positives); one threshold for each subset,
target-present and target-absent scenes together, at one false positive a frame; recall of
visible target-frames at it:

| Integrator | All 600 scenes: T_1, sigma; recall | No cloud, ground-stabilized / target-following | One layer | Two layers |
|---|---|---|---|---|
| N (front end alone) | 30.1; 0.045 | 0.996 / 0.995 | 0.056 / 0.003 | 0.000 / 0.000 |
| S5 | 14.0; 0.484 | 0.994 / 0.993 | 0.551 / 0.565 | 0.204 / 0.155 |
| S9 | 16.1; 0.539 | 0.994 / 0.993 | 0.611 / 0.642 | 0.262 / 0.194 |
| S17 | 18.3; 0.565 | 0.993 / 0.991 | 0.637 / 0.686 | 0.299 / 0.202 |
| B | 12.9; 0.621 | 0.978 / 0.978 | 0.677 / 0.701 | 0.345 / 0.332 |

File: `docs/results_data/track_integration/handoff_0015_ws5-p5-2_held-out-and-reserved/p5_2.md`,
"Pooled over the group", rows "pick".

- **Per scene, the three splits agree.** Median recall at per-scene T_1 over target-present
  scenes, S9 with one cloud layer, ground-stabilized and target-following: validation (0 to
  599) 0.722 and 0.712, test (600 to 2399) 0.698 and 0.695, test (2400 to 2999) 0.700 and
  0.739. Over all target-present scenes N reads 0.313,
  0.306, 0.279 and S9 0.642, 0.628, 0.635 (same file, "Median recall at own T_1").
- **Micro-averaged over every scene of a split, at the split-level threshold**, S9 has T_1
  and recall 16.1 and 0.564 on the validation scenes, 15.2 and 0.578 on test scenes 600 to
  2399, 16.1 and 0.539 on test scenes 2400 to 2999 (same file).
- **B's and S17's lead needs ground truth to read.** Test scenes 2400 to 2999, with no cloud,
  ground-stabilized, median per-scene T_1 strict against track-aware: S9 11.2 against 5.5, S17 19.6 against 5.6, B
  60.2 against 4.6 (same file, "Strict beside track-aware").
- **The per-scene input-selection rule** gave A1 to every scene with no cloud (110, 364 and
  106 on the three splits) and A3 to every cloud scene but one (490 of 490, 1435 of 1436, 494
  of 494); the one is a target-absent scene whose cloud A1 reads as clear (same file, "The pick"; and
  `p5_2_pick_misses_heldout.txt` in the same folder).
- **A3's residual is not white**: correlation between frames -0.208 at lag 1, between
  neighbouring pixels 0.239 and 0.250, target-absent validation scenes
  (`docs/results_data/track_integration/handoff_0013_ws5-p5-1_track-integration/tables.md`,
  "Item 6").

## 10. Stage 3 on layered chips

Stage 3 here is the model `segmenter_m3_t10_c2_ep135` (M): `VolumetricUNet(32)`
given five channels of each 128 x 128 x 64 chip (the raw chip, the A3 and A1
residuals, and where each residual exists), trained on the 31 001 chips of
T10 in a first run and a warm restart of 150 intervals each (33 750
optimizer steps each; `docs/segmenter.md`). It is not integrated behind
Stage 1 and the classifier; every number below is the model alone on chips
cut from the synthetic layered scenes. Beside it: the three single-channel
models it was compared with, S-A3 (`a3_t10_c2` ep130), S-A1 (`a1_t10` ep145)
and S-raw (`raw_t10` ep140); E3, an ensemble of those three models by logit
averaging (three forward passes per chip); and five non-learned baselines: the
one-frame contrast baseline (R0), the median over time without and with
registration (R1, R2), and a matched filter on the A1 and A3 residuals (N on
A1, N on A3).

**How to read the numbers.** Recall is the share of counted visible
target-frames on which the scorer places a detection (a local maximum within
2 px) at or over the threshold. `T_1` is the threshold at which a split of
600 chips makes one false positive per 16 chip-frames, which is one false
positive per 512x512 scene-frame in areal density. Every threshold was set
on the validation chips 0 to 599 (the record's "development" chips), which
also selected each model's checkpoint, and frozen; the test chips 2400 to
2999 were then scored once, so the test set has been used. Both splits hold 600 chips, 450
with a target. "Raw region" is the whole evaluation region of a chip (the
voxels a metric is computed over), where M and S-raw have a score; a model
trained on a residual input is scored over the voxels where its residual
exists. Each model is one run.

Every table below is read from
`docs/results_data/stage3/handoff_0033_ws6-p6-3_reserved-chips/tables_reserved.md`
unless it names another file. Each cell gives the test figure, then the
validation figure in brackets.

### Micro-averaged recall at the frozen `T_1`, by cloud-layer count

| Row | Region | Frozen `T_1` | All | No cloud | 1 layer | 2 layers | False positives per 16 chip-frames |
|---|---|---|---|---|---|---|---|
| **M** | raw | 6.3 | **0.8984** (0.9011) | 0.9912 (0.9943) | 0.9181 (0.9243) | 0.8246 (0.8066) | 0.944 (0.991) |
| **M** | `a1_and_a3` | 6.3 | 0.9022 (0.9050) | 0.9915 (0.9945) | 0.9213 (0.9293) | 0.8308 (0.8120) | 0.905 (0.938) |
| S-A3 | own | 7.1 | 0.8574 (0.8600) | 0.9733 (0.9834) | 0.8791 (0.8941) | 0.7690 (0.7313) | 0.992 (0.959) |
| S-A1 | own | 7.1 | 0.8060 (0.8245) | 0.9704 (0.9841) | 0.8315 (0.8511) | 0.6885 (0.6787) | 0.748 (0.983) |
| S-raw | raw | 8.0 | 0.7757 (0.7922) | 0.9158 (0.9436) | 0.7960 (0.8237) | 0.6773 (0.6463) | 0.648 (0.991) |
| E3 | raw | -2.9 | 0.8912 (0.8962) | 0.9851 (0.9947) | 0.9132 (0.9208) | 0.8135 (0.7961) | 0.896 (0.992) |
| R0 | raw | 177.5 | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.378 (0.999) |
| R1 | raw | 331.5 | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.920 (0.998) |
| R2 | raw | 293.9 | 0.0000 (0.0001) | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0003) | 0.708 (0.998) |
| N on A1 | raw | 348.7 | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.690 (1.000) |
| N on A3 | raw | 38.2 | 0.0001 (0.0005) | 0.0000 (0.0000) | 0.0001 (0.0008) | 0.0002 (0.0005) | 0.457 (1.000) |

*Source: `tables_reserved.md` section 1. A model's `T_1` is a logit; a
baseline's is in read-noise sigma. "own" for S-A3 and S-A1 is the region
where the residual exists; the table's "full" rows. On the test chips M makes
0.402 (0.488) false positives per 16 chip-frames on the chips with no target
and 1.124 (1.159) on those with one.*

M's micro-averaged recall moved by 0.003 between the two splits. Under two
cloud layers it read 0.018 higher on the test chips and under one layer 0.006
lower. The test chips hold fewer counted target-frames with no cloud and
fewer bright ones: 0.681 of them at 8 sigma or more against 0.720 on the
validation chips
(`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F10_target_light.csv`).
M's split-level `T_1` on the test chips is 6.3 as well, so its threshold
carried over (`tables_reserved.md` section 3). S-raw's and S-A1's did not: at
their frozen `T_1` they made 0.648 and 0.748 false positives per 16
chip-frames where they were set for 1, and at the test chips' split-level
`T_1` (7.5 and 6.8) they read 0.8020 and 0.8195. The non-learned baselines
read about 0 at one threshold over a split because the cloudy chips set that
threshold high (38.2 to 348.7 sigma).

![Micro-averaged recall at the frozen threshold on validation and test chips, and false positives](figures/stage3_F6_development_against_reserved.png)

*Each model row over `a1_and_a3` at its frozen `T_1`, light bars validation,
solid bars test, with the false positives each made on the right. Look
at the right panel before comparing recalls: S-raw and S-A1 were read at a
stricter point than M. Data:
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F6_development_against_reserved.csv`.*

### By the target's peak signal, and followed targets apart

Micro-averaged recall at the frozen `T_1` (all chips; raw region for M, S-raw
and E3, own evaluation region for S-A3 and S-A1), by the target's own peak signal in the
frame in read-noise sigma, and for the followed target (the one a
target-following scene's pointing follows) against all others.

| Row | < 2 sigma | 2 to 4 | 4 to 8 | >= 8 | Followed targets | Others | Targets detected in half their frames |
|---|---|---|---|---|---|---|---|
| **M** | 0.208 (0.205) | 0.510 (0.463) | 0.892 (0.889) | 0.983 (0.986) | 0.892 (0.928) | 0.899 (0.899) | 0.877 (0.874) |
| S-A3 | 0.115 (0.106) | 0.377 (0.341) | 0.810 (0.791) | 0.967 (0.969) | 0.862 (0.880) | 0.857 (0.859) | 0.847 (0.840) |
| S-A1 | 0.058 (0.071) | 0.235 (0.205) | 0.687 (0.688) | 0.947 (0.958) | 0.759 (0.804) | 0.809 (0.826) | 0.782 (0.775) |
| S-raw | 0.050 (0.054) | 0.200 (0.175) | 0.604 (0.592) | 0.931 (0.940) | 0.730 (0.768) | 0.778 (0.794) | 0.749 (0.744) |
| E3 | 0.225 (0.218) | 0.508 (0.458) | 0.855 (0.862) | 0.983 (0.985) | 0.880 (0.905) | 0.892 (0.896) | 0.867 (0.860) |

*Source: `tables_reserved.md` section 1, "By the target's light". Every
non-learned baseline reads 0.000 in every band (0.001 at most for N on A3 on
the validation chips). The raw region holds 80 892 counted visible
target-frames on the test chips and 79 357 on the validation chips; under 2 sigma 3 656 and
3 635 of them, 2 to 4 sigma 5 221 and 4 889 (`F10_target_light.csv`).*

Followed targets are M's largest departure: 0.892 on the test chips
against 0.928 on the validation chips, while the other targets read 0.899
on both. On the validation chips, followed targets had read as high as the
others once the model had three inputs.

![Counted visible target-frames by peak-signal band on the validation and test chips](figures/stage3_F10_target_light.png)

*Shares and counts of counted visible target-frames in four peak-signal
bands, raw region. Look at the two right-hand pairs: the test chips hold more
target-frames at 4 to 8 sigma and fewer at 8 or more, which explains most of
the difference in micro-averaged recall. Data:
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F10_target_light.csv`.*

### Macro-averaged recall over chips, each at its per-chip `T_1`

The statistic the checkpoints were selected by: each chip's recall at its
per-chip `T_1` (set just over its fifth-highest false-positive candidate
detection, which is coarse), averaged over the chips that hold a counted
visible target-frame.

| Row | All | No cloud | 1 layer | 2 layers |
|---|---|---|---|---|
| **M** | **0.8636** (0.8499) | 0.9974 (0.9970) | 0.9092 (0.8978) | 0.7558 (0.7298) |
| S-A3 | 0.8346 (0.8245) | 0.9736 (0.9836) | 0.8736 (0.8866) | 0.7304 (0.6836) |
| S-A1 | 0.7945 (0.7846) | 0.9927 (0.9955) | 0.8445 (0.8337) | 0.6539 (0.6326) |
| S-raw | 0.7897 (0.7744) | 0.9590 (0.9687) | 0.8396 (0.8217) | 0.6617 (0.6322) |
| E3 | 0.8600 (0.8502) | 0.9968 (0.9968) | 0.9039 (0.8921) | 0.7526 (0.7364) |
| R0 | 0.0099 (0.0137) | 0.0449 (0.0585) | 0.0041 (0.0053) | 0.0011 (0.0005) |
| R1 | 0.0367 (0.0514) | 0.1987 (0.2153) | 0.0072 (0.0192) | 0.0021 (0.0003) |
| R2 | 0.1285 (0.1596) | 0.6932 (0.7009) | 0.0346 (0.0539) | 0.0016 (0.0005) |
| N on A1 | 0.1879 (0.2237) | 0.9976 (0.9961) | 0.0421 (0.0604) | 0.0000 (0.0071) |
| N on A3 | 0.3282 (0.3589) | 0.6836 (0.6597) | 0.3642 (0.4043) | 0.1374 (0.1609) |

*Source: `tables_reserved.md` section 2, the "full" rows. At its per-chip
`T_1` a baseline works where it was built to: N on A1 reads 0.9976 with no cloud and
0.0421 under one layer.*

Where A3 has no residual (6 487 counted target-frames on the test chips,
5 907 on the validation chips), M detects 0.855 (0.855) of them at its frozen
`T_1`; under two layers 0.756 (0.739) (`tables_reserved.md` section 4).
Inside the chip, M's voxel Dice at its frozen threshold of best Dice (logit
6.4) is 0.9064 (0.9101), and S-A3's 0.8837 (0.8907) (section 5).

### The validation chips: the four inputs side by side

Over `a1_and_a3`, the region every input has (73 409 counted target-frames on
436 chips), at each model's split-level `T_1`.

| Model | Input | Micro-averaged: all / 0 / 1 / 2 layers | Macro-averaged chip recall at per-chip `T_1`, all |
|---|---|---|---|
| `raw_t10` ep140 | raw | 0.7977 / 0.9469 / 0.8306 / 0.6520 | 0.7805 |
| `a1_t10` ep145 | A1 | 0.8277 / 0.9838 / 0.8556 / 0.6834 | 0.7898 |
| `a3_t10` ep135 | A3 | 0.8415 / 0.9750 / 0.8794 / 0.7010 | 0.8187 |
| `a3_t10_c2` ep130 | A3, warm restart | 0.8602 / 0.9834 / 0.8943 / 0.7315 | 0.8246 |
| `m3_t10` ep145 | raw + A3 + A1 | 0.8922 / 0.9938 / 0.9170 / 0.7902 | 0.8430 |
| `m3_t10_c2` ep135 (M) | raw + A3 + A1, warm restart | 0.9050 / 0.9945 / 0.9293 / 0.8120 | 0.8579 |

*Source: `docs/results_data/stage3/handoff_0029_ws6-p6-2e_m3-t10-close/report_first_report.md`
("Chosen weights over `a1_and_a3`, by cloud-layer count") for the first five
rows and `tables_reserved.md` (validation figures in brackets) for M; the
same values to more digits are in
`docs/results_data/stage3/handoff_brief_0018_ws6_result_figures/F1_development_by_input.csv`.*

Ensembles by logit averaging read a little higher than M at three or four
forward passes per chip: the three single-channel models (E3) 0.9052, the first run's
5-channel early-fusion model with S-A3 0.9060, and those two with S-raw and
S-A1 0.9115, micro-averaged over `a1_and_a3` on the validation chips
(`docs/results_data/stage3/handoff_0029_ws6-p6-2e_m3-t10-close/means_tables.md`).
Only E3 was scored on the test chips.

![Micro-averaged recall and macro-averaged chip recall of the four inputs on the validation chips, by cloud layers](figures/stage3_F1_development_by_input.png)

*The table above as bars; hatched bars are warm restarts. Look at the
two-layer subset, where the inputs part most. Data: `F1_development_by_input.csv`.*

### Training-set scores

Macro-averaged chip recall at per-chip `T_1` on chips 600 to 2399, which every
T10 run trained on, beside the validation chips, each run over its own evaluation region.

| Run | Training: all / 0 / 1 / 2 layers | Training minus validation: all / 0 / 1 / 2 | Training, micro-averaged (its split-level `T_1`) |
|---|---|---|---|
| **M** (`m3_t10_c2` ep135) | 0.875 / 0.996 / 0.905 / 0.786 | 0.025 / -0.001 / 0.007 / 0.056 | 0.910 (6.0) |
| `m3_t10` ep145 | 0.859 / 0.995 / 0.892 / 0.758 | 0.023 / -0.001 / 0.012 / 0.046 | 0.892 (6.0) |
| S-A3 (`a3_t10_c2` ep130) | 0.841 / 0.985 / 0.882 / 0.731 | 0.017 / 0.002 / -0.005 / 0.048 | 0.868 (7.1) |
| S-A1 (`a1_t10` ep145) | 0.810 / 0.994 / 0.846 / 0.683 | 0.025 / -0.001 / 0.013 / 0.050 | 0.834 (6.8) |
| S-raw (`raw_t10` ep140) | 0.806 / 0.972 / 0.831 / 0.699 | 0.032 / 0.003 / 0.009 / 0.067 | 0.815 (7.5) |

*Source: `docs/results_data/stage3/handoff_0031_ws6-p6-2f_m3c2-close/train_training_side.md`.
The training chips are T1's 1 800, which T10 holds among 31 001; the
non-learned baselines were not scored there.*

## 11. What has not been measured

- Per-mover recall (only per group).
- Anything end to end at 1024², including Stage 1 memory and wall time for
  inference at 1024².
- Stage 3 in the pipeline, behind Stage 1 and the classifier (any end-to-end
  segmentation metric).
- Stage 3 trained or scored on targets faster than 2.0 px/frame or on real
  backgrounds, or trained beyond a 33-step smoke test on an x86-64 GPU; a
  repeated run with another seed of any Stage 3 model.
- The classifier on deployment-style crops after a retrain.
- Stage 1 training on the shipped Tier 1 stack beyond one timed 512² epoch;
  multi-seed variance of the shipped recipe.
- Any real (non-synthetic) imagery.
