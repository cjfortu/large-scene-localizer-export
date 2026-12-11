# Architecture: the shipped system as built

Words this page uses in a project sense (stage, front end, residual, chip, target and
group, target-frame, target-present and target-absent, target-following scene,
cosmic-ray hit) are defined where first used and collected in
[the glossary](glossary.md). A stage is one model or non-learned step of the detection
cascade.

**What this is.** A three-stage pipeline for finding small movers in a large
video volume, and two non-learned stages that work on the same
volumes: a front end that removes the background, and track-before-detect (the
component named track integration).
Stage numbering lives here and in the docs only; packages carry role names:
Stage 1 (the region-proposal model; the record's "gate") = `localizer.gate`, Stage 2 = `localizer.classifier`, Stage 3 =
`localizer.segmenter`. The front end and track integration are modules of
`localizer.gate`.

**State.** Stage 1 -> classifier is measured end to end on 512x512 synthetic
swarm scenes. Stage 3 is trained and scored on 128 x 128 x 64 chips of
synthetic layered scenes, given the raw chip and the front end's A1 and A3
residuals; its weights are `segmenter_m3_t10_c2_ep135` (the checkpoint saved
after interval 135, at 30 375 optimizer steps, of its run; an interval is 225
optimizer steps). Stage 3 is not
integrated: no code runs it behind Stage 1 and the classifier, and the two
halves were measured on different scene families.

The original design (`docs/concept/stage1_concept.pdf`, a bidirectional-Mamba
region-proposal network over a 1024² volume with motion-direction heads and
connected-component patch extraction) is the *original design, since
diverged*. Where it and this page disagree, this page describes the code.

## Data contract

There are two families of synthetic scenes. The **swarm sets**
(`localizer.synth.swarm`) train and measure Stage 1 and the classifier; the
**layered sets** (`localizer.synth.layered`: terrain, cloud layers, point
targets, sensor artifacts, and a line of sight that may follow a target)
train and measure the front end, track-before-detect and Stage 3. A provided
scene set enters on the layered sets' layout, which `docs/external_scenes.md`
states in full and `scripts/data/check_scene_set.py` checks. The rest of this
section is the swarm sets' layout.

Every swarm dataset is a directory `<dataset>/{data_all,label_msk}/`
produced by `localizer.synth.swarm`:

| File | Content |
|---|---|
| `data_all/vid{idx}_{label}.npy` | `(T, H, W)` uint8 video, T = 64 |
| `label_msk/vid{idx}_{label}_mask.npy` | `(T, H, W)` uint8 ground-truth mask (0 or 255), all zeros when `label` = 0 |

`label` is 1 (at least one target present) or 0 (target absent).
`localizer.common.data.MoverDataset` loads a pair as float32 scaled to
`[0, 1]` with a leading channel axis: `volume` `(1, T, H, W)`, `mask`
`(1, T, H, W)`, `label`. With `output_resolution: low_res` (Stage 1) it also
returns the ground-truth mask max-pooled by `low_res_pool` = `(2, 4, 4)` over
`(T, H, W)`, plus the full-resolution mask as `mask_full`.

## Stage 1: region-proposal model (`localizer.gate`)

Factory `localizer.gate.model.build_segmenter_v0_7(arm=2, nfeats=32,
fusion="sum", stem_stride=2)`, class `Stage1V07Arm2CnnMambaLowRes`. (The
`segmenter` in the factory name is historical: Stage 1 began as a
segmentation network. The other factories in `gate/model.py` are kept for
provenance and are not used by the shipped system.)

Shapes for one 512² scene (B = 1):

| Layer | Output `(B, C, T, H, W)` |
|---|---|
| input | `(1, 1, 64, 512, 512)` |
| `down1` stride-(1,2,2) stem, two 3x3x3 conv + BN + ReLU | `(1, 32, 64, 256, 256)` |
| `pool1` MaxPool3d(2) | `(1, 32, 32, 128, 128)` |
| `down2` DoubleConv3D | `(1, 64, 32, 128, 128)` |
| `mamba2` TemporalMambaBlock: forward + backward Mamba over T at every (h, w), summed, with a skip connection | `(1, 64, 32, 128, 128)` |
| `pool2`, `down3` | `(1, 128, 16, 64, 64)` |
| `pool3`, `down4` | `(1, 256, 8, 32, 32)` |
| `head` 1x1x1 conv -> 1 logit | `(1, 1, 8, 32, 32)` |
| trilinear resize to `(T/2, H/4, W/4)` | **`(1, 1, 32, 128, 128)` logits** |

So the output grid is `(2, 4, 4)` coarser than the input (one logit per
2 frames x 4 x 4 px), but the head's native resolution is 8 frames x
16 x 16 px; the last step only interpolates. The same code accepts any H, W
divisible by 32 (at 1024² the output is `(32, 256, 256)`). 3,580,705
trainable parameters.

Training target: the ground-truth mask max-pooled to the same `(32, 128, 128)` grid,
weighted BCE with `pos_weight` set from `target_positive_pixels_per_frame`
(91 -> about 180 at 512²).

Mamba backend: `localizer.gate.blocks` imports the fused CUDA kernels from
`mamba_ssm` when installed, otherwise a pure-PyTorch reference
(`localizer.gate.mamba_ref`) with identical parameter names, so the same
`state_dict` loads either way. `LSL_FORCE_MAMBA_REF=1` forces the reference.
`localizer.gate.blocks.MAMBA_BACKEND` says which one is active.

<!-- Sources: shapes traced by forward hooks on build_segmenter_v0_7(arm=2,
stem_stride=2) at 128² input (down1 (1,32,64,64,64) ... head (1,1,8,8,8),
out (1,1,32,32,32)), scaled by the code's fixed strides; 512² output
(1,1,32,128,128) also stated in src/localizer/pipeline/system_eval.py
gate_chip_flags; 3,580,705 trainable params: originating repo
documents/notes/v0_7_step11_measurement.md ("Trainable params | 3,580,705")
and the same hook run; pos_weight 16384/91 = 180: configs/gate/A_stem2_bs1.yaml
comment. -->

## From Stage 1 logits to chips (the measured pipeline)

`localizer.pipeline.system_eval` and `localizer.pipeline.per_target_recall`
do this, per 512² scene:

1. Threshold `sigmoid(logits) > 0.5` on the `(32, 128, 128)` grid.
2. Partition the scene into a fixed **4 x 4 grid of 128 x 128 px chips**
   (32 x 32 cells of the low-res grid each). A chip is a **proposal** if any
   voxel in it, at any frame, is above threshold.
3. Crop each proposal chip from the input at full resolution:
   `(1, 1, 64, 128, 128)`, and run the classifier on it.
4. A chip is a **detection** if the classifier's probability is > 0.5.

This fixed-grid rule is what every system number in `docs/results.md` uses.

`localizer.gate.metrics.extract_proposals` is a different, finer-grained
proposal mechanism: 26-connected components of the thresholded logits, each
turned into a patch centred on the component centroid and clamped in bounds,
ranked by mean probability. It feeds Stage 1's training-time detection
metrics (`cluster_recall`, `recall@K` in `DetectionEpochAccumulator`); it is
**not** what the measured pipeline uses. Do not add post-processing on top of
Stage 1 output until the integration work calls for it.

## Stage 2: classifier (`localizer.classifier`)

`Mover3DCNNTrans(t_dim=64, attn_type="full", head_type="flatten",
return_logits=False)`: three stages of `Conv3d 3x3x3 + BN + ReLU +
MaxPool3d(2)` (1 -> 32 -> 64 -> 128 channels), a global relative-position
self-attention block over the `8 x 16 x 16 = 2048` bottleneck tokens, then an
MLP head with dropout. Input `(B, 1, 64, 128, 128)`, output `(B,)`
probabilities (sigmoid applied inside `forward`).

**The 128² chip contract.** The classifier only accepts 128 x 128 x 64 input:
the head's linear layer is sized for a 16 x 16 spatial bottleneck. It was
trained on whole 128² *scenes* (each holding at most one anomalous mover in a
background swarm) and is evaluated in the pipeline on 128² *crops of 512²
scenes*, where targets can sit off-centre, be cut by the chip border, or come
in clusters. That mismatch drives most of the system's remaining missed
targets (false negatives); see `docs/classifier.md`.

## The front end (`localizer.gate`, non-learned)

The front end turns a layered scene into residuals: the frames minus a
prediction of what does not move with a target, in read-noise sigma. Nothing
in it is fitted to training data. Its components, each with its config under
`configs/gate/`:

1. **Artifact correction** (`sensor_artifacts`): hot pixels and single-frame cosmic-ray hits, each
   one pixel wide and so sharper than any light through the optics, are
   found and replaced on the unregistered frames.
2. **Alignment** (`terrain_alignment`): the frames are registered on the
   ground. In a scene whose line of sight follows a target (a target-following
   scene), the pointing path is undone first (`pointed_front_end`), so the alignment again finds
   the ground as the motion with the least travel over the scene. It models
   translation only, and it needs ground that every frame of the scene
   shares; a target-following scene whose line of sight travels too far is refused.
3. **Removal** (`front_end_arms`): method variant **A1** is the median over time
   of the registered frames; variants **A3** to **A5** subtract a predictor fitted to each
   scene (`scene_predictor`) on the frames 1 and 2, 2 and 4, or 4 and 8 away.

`scripts/data/write_front_end_residuals.py` writes the A1 and A3 residuals of
a scene set, each `(T, H, W)` float16 in read-noise sigma in the sensor's
frame, 0 where the variant has no residual, with where each has one. Those are
two of Stage 3's inputs. What the method variants were measured to do: `docs/front_end.md`.

## Track integration (`localizer.gate.track_integration`, non-learned)

Sums one front-end residual's matched-filter score along the paths a target
could take over the ground (straight segments over 5, 9 or 17 frames, or a
path whose velocity changes by at most one step a frame) and keeps, per
voxel, the best sum. A per-scene input-selection rule chooses A1 or A3 for each scene. It was scored on
the layered scenes as a number a learned stage has to beat. Stage 3 does not
use it, and no other stage reads its output. `docs/track_integration.md`.

## Stage 3: segmenter (`localizer.segmenter`, not integrated)

`VolumetricUNet(nfeats=32, in_channels=5)`: a four-stage 3D U-Net encoder
(DoubleConv3D + MaxPool3d(2)), a bottleneck of a 1x1x1 patch-embed (256 ->
512 channels) and two 3D Swin blocks (window `(2, 4, 4)`, 16 heads, the
second shifted), and a four-stage transposed-conv decoder with skip
connections. Only the first convolution sees the input's channel count.

**The chip.** One cell of the 4 x 4 grid of 128 px cells over a 64 x 512 x
512 layered scene, all 64 frames, the same grid the pipeline cuts for the
classifier (`localizer.synth.layered_chips`). Input `(B, 5, 64, 128, 128)`
float32, built by `localizer.segmenter.chip_data` for the input configuration `raw_a3_a1`,
channels in this order:

| Channel | Content |
|---|---|
| 0 | the raw chip: `(counts - m) / read noise`, `m` the median of the chip's own voxels, nothing clipped |
| 1 | the A3 residual of the scene, cut at the chip's cell, in read-noise sigma, 0 where A3 has none |
| 2 | the A1 residual, the same way |
| 3 | where A3 has a residual, 1.0 or 0.0 |
| 4 | where A1 has a residual, 1.0 or 0.0 |

No pointing path, cell position or label is given to the model. Output
`(B, 1, 64, 128, 128)` logits, no activation. The chip scorer
(`scripts/segmenter/score_chips.py`) turns logits into detections (the record's "marks"): a detection is a
local maximum of the logit within 2 px in its frame, at or over the
threshold, and a target-frame (one target in one frame) is a true positive
when a detection lies within 2 px of the target's recorded position. The threshold
frozen for the shipped weights is held in their manifest and belongs to
those weights alone. The same model trains on a
single-channel input (input configurations `raw`, `a1`, `a3`) or on `raw_a3` (3
channels, early fusion); the `raw` input configuration needs no front end and no pointing path.

**Not integrated.** No code in `localizer.pipeline` calls Stage 3. Stage 1
and the classifier were trained and measured on swarm scenes, Stage 3 on layered
scenes, so the pipeline's numbers and Stage 3's do not chain. Running Stage 3
behind the classifier is candidate work (`docs/limitations.md`, C1).

The earlier segmenter, `segmenter_volseg_ep19`, is the same class with one
input channel, trained on whole 128 x 128 x 64 swarm scenes and scored by
Dice; Stage 3 does not use it (`docs/segmenter.md`).

## What "region" and "target" mean

The Stage 1 and classifier numbers count targets as groups; the front end,
track-before-detect and Stage 3 numbers count target-frames.

| Term | Meaning in this code and in the reported numbers |
|---|---|
| **chip** / region | One cell of the fixed 4 x 4 grid of 128 x 128 px tiles over a 512² scene. The pipeline code hardcodes this grid (`NCHIP = 4`), so it runs on 512² scenes only; 1024² would need an 8 x 8 grid. |
| **cell** | One of the 8 x 8 = 64 tiles of 64 x 64 px (16 x 16 low-res voxels, time-collapsed) used by Stage 1's per-cell scoring (`scripts/gate/rescore_percell.py`). |
| **target** | A 3D 6-connected component of the ground-truth mask over `(T, H, W)`: a *group* of movers. Crossing or touching tracks merge into one group, so the group count is a lower bound on the mover count. |
| **detected** (per target; the record's "caught") | At least one chip touched by the group is both proposed by Stage 1 and accepted by the classifier ("any-chip"). The "centroid" variant (centroid-chip recall) is stricter: it requires the chip under the group's centroid. |
| **false detection** | A classifier-accepted proposal chip that holds no ground-truth voxel. |
| **target-frame** (layered scenes) | One target in one frame, at the position the scene record holds. It is **counted** when it is visible and lies at least 12 px inside the *scene's* edge (the scorer's default `--edge-px`); recall in Stage 3 is the share of counted visible target-frames that a detection lies within 2 px of. |
| **false positive** (layered scenes; the record's "off-target mark") | A detection more than 2 px from every target's position in its frame. Thresholds are set by the rate of these: `T_1` is the score at or above which a subset of chips has one false positive per 16 chip-frames. |

<!-- Sources: cell grid, thresholds and target definition:
src/localizer/pipeline/system_eval.py (NCHIP 4, CHIP_IN 128, CHIP_LR 32, THR 0.5)
and src/localizer/pipeline/per_target_recall.py (target_components: 3D label of
mask_full, centroid chip); originating run artifact
analysis/stage1_v0_10_percell/per_target_recall.json meta.target_def
"3D ... (6-conn) of mask = connected target GROUP"; cell grid:
scripts/gate/rescore_percell.py docstring (8x8 = 64 cells, 16x16 prediction-voxel
blocks). -->

## Known to be wrong or unfinished here

- Stage 3 is not wired in; the end-to-end pipeline stops at the
  classifier, and its numbers are on a different scene family from Stage
  3's.
- The front end models translation only and refuses a target-following scene whose
  frames share too little ground; Stage 3's early-fusion input configuration then
  has no input for that scene and only the `raw` input configuration applies.
- The classifier's input contract is fixed at 128 x 128 x 64.
- Stage 1's per-cell discrimination is weak (it predicts about 40% of cells
  positive on the average target-absent scene); the classifier absorbs it. Numbers in
  `docs/gate.md` and `docs/results.md`.
- 1024² is architecturally supported by Stage 1 but not measured end to end.

Full list: `docs/limitations.md`.
