# History: how the architecture got here

Words this page uses in a project sense (stage, front end, residual, chip, target and
group, target-frame, target-present and target-absent, cosmic-ray hit) are defined where
first used and collected in [the glossary](glossary.md). A stage is one model or
non-learned step of the detection cascade;
Stage 1 is its region-proposal model (the record's "gate"). A cell in the Stage 1 rows
below is one tile of the grid Stage 1 is scored on, as defined in
`docs/architecture.md`, "What "region" and "target" mean".

**What this is.** A short orientation for why the shipped system looks the
way it does, so that retired ideas are not re-tried blind. **State:** Stage 1
-> classifier is measured end to end on 512x512 synthetic swarm scenes.
Stage 3 uses the weights `segmenter_m3_t10_c2_ep135` (the checkpoint saved
after interval 135, at 30 375 optimizer steps, of its run; an interval is 225
optimizer steps), trained and scored on
chips of synthetic layered scenes with the front end's residuals as inputs,
and is not integrated behind Stage 1 and the classifier.

## The starting point (March 2026)

The original design (`docs/concept/stage1_concept.pdf`) was a two-stage
pipeline: a bidirectional-Mamba region-proposal network over the full
1024 x 1024 x 64 volume, followed by an existing 3D U-Net + Swin segmenter
on 128 x 128 x 64 patches. The segmenter (today's Stage 3) and a 3D CNN +
attention mover classifier (today's Stage 2) were recovered from earlier
work and validated on whole 128x128 swarm scenes. The first table below is
about building the first stage; the section after it is what came after.

## Stage 1, in order

| Round | What was tried | Verdict |
|---|---|---|
| Phase A (April) | Mamba state-space backbone over projected 256² frames | **Retired.** Could not localize: single-scene overfit F1 0.545 against a bar of 0.80; multi-scene val F1 0.024. A skip path carried most of the gradient. |
| Day 0 - 0.6 (May) | Hand-built motion features, then optical flow, then a per-pixel signal check, all at 256² | **Negative.** Best was 0.170 of empty area discarded at 0.964 recall (needed 0.75 at 0.95); per-pixel signal weak. A learned 3D model is needed. |
| Day 1 | Learned 3D stem, then temporal collapse to a 2D ConvNeXt | **Retired.** Held-out AUC peaked at 0.652 at epoch 2 and fell to 0.349 by epoch 20; judged unlikely to work on this task. |
| Day 2 | 3D CNN + Swin vs the Day 1 network at 128² | Null result; not merged. |
| v0 | Reproduce the recovered pure-convolution 3D network, trained with a per-voxel loss, as a Stage 1 model, four bottleneck variants, 128² | **Learns** (trajectory Dice up to 0.906), but val-loss checkpoint selection saved weak epochs. Checkpoint criterion changed to Dice from here on. |
| v0.5 | Temporal-axis variants (wide kernels, delayed pooling, dilation), 128² | Isotropic 3x3x3 baseline won (Dice 0.849). |
| v0.6 | CNN + Mamba hybrid vs pure Mamba, full-res vs low-res head, 128² | **Family settled: CNN + Mamba hybrid** (low-res condition Dice 0.903). Pure Mamba unstable (gradient explosions). |
| v0.7 - v0.8 | Pure-Mamba rescue attempts; the hybrid at 1024² (stride-2 stem added to fit memory: 111 GiB -> 31.8 GiB) | Pure Mamba failed to learn spatial discrimination at 1024². The 1024² hybrid was stable but weak; a low false-positive rate on target-absent scenes identified as the missing property. |
| v0.9 | Controlled isolation on a new multi-target 128² set | Hybrid passes (Dice 0.868); pure Mamba fails both ways. Pure Mamba deferred as a research line. |
| Collapse diagnostic | Which knob causes the collapse on target-absent scenes at scale | Scale-intrinsic, not a config knob; the drop in Dice on target-present scenes traced to the stride-2 stem. |
| 512² Stage 1 diagnostic | Move to 512² as the working scale | A low false-positive rate on target-absent scenes is attainable at 512² (pos_weight about 180). 512² becomes the measurement scale. |
| v0.10 | Condition A (no weight EMA; the scheduler cuts the learning rate by a factor of 0.5 at each reduction), B1 (+EMA), B2 (+EMA, and a factor of 0.25 where A and B1 use 0.5: the spec's "LR floor", with `min_lr` at 0) at 512² | Initially framed as "stabilize the absent side; EMA passes". **Framing retired** by the system verdict below. |
| System verdict | Score the Stage 1 models per cell, then run Stage 1 -> classifier end to end | **Condition A is Stage 1.** Group-level recall 0.949 at about 0 false detections per scene; the classifier absorbs Stage 1's high false-positive rate; 87% of the remaining false negatives are at the classifier. EMA cut recall to fix a high false-positive rate the system already absorbs. No more Stage 1 stabilization; no architecture pivot. |
| Precision ladder (closed end of June) | Cheap Stage 1 precision levers at 512²: replicate padding, stride-1 stem, cell-focal loss | None reached both goals. Cell-focal loss (L3) is the best-balanced lever and the recipe named for the next decoder round; stride-1 collapses after about epoch 3; runs of the same config converge to one of two distinct solutions. |

<!-- Sources (originating repository, Results-Handoffs/history/):
stage1_phase_a_retired_handoff.md ("0.5454 (ep 200)", "F1 > 0.80",
"val_f1 = 0.0241", skip path "65-76% of the gradient");
stage1_day0_bank_baseline_handoff.md, stage1_day0_5_diagnostic_handoff.md
("empty-discarded 0.170 at recall 0.964"), stage1_day0_6_perpixel_diag_handoff.md;
stage1_day1_3d_learning_handoff.md ("0.652 at epoch 2" ... "0.349 by epoch 20");
Day 2: recon_2026_05_16_reorg.md (null result, not merged);
stage1_v0_partial_results_handoff.md ("A at ep 69 ... 0.906");
stage1_v0_5_handoff.md ("0.8493 (ep 115)"); stage1_v0_6_handoff.md
("0.9034 at ep 81", "gradient explosions"); stage1_v0_7_handoff.md and
documents/notes/v0_7_step11_measurement.md (111.61 / 31.82 GiB);
stage1_v0_8_handoff.md; stage1_v0_7_v0_8_hybrid_rescore_handoff.md;
stage1_v0_9_handoff.md ("best_unsplit_dice = 0.8678 @ ep 40");
stage1_hybrid_collapse_isolation_diagnostic_handoff.md;
stage1_gatediag_512_phase2_handoff.md; stage1_gate_viability_system_handoff.md;
stage1_gate_precision_ladder_512_handoff.md. Dice values in v0-v0.9 are the
training-time unsplit Dice of those rounds, not comparable with the 512²
per-cell numbers. -->

## After Stage 1: layered scenes, a front end, Stage 3 on chips

**A non-learned baseline on the swarm sets.** With the Stage 1 model chosen, a
register-and-subtract baseline with no fitted parameter was scored on Stage 1's own
512x512 validation split. It predicted no target-absent cell positive and reached
per-cell recall 0.9937, against Stage 1's 0.9485 with 40.2 percent of absent cells
predicted positive, and
group-level recall 0.9546 through the classifier, against 0.9486. The swarm
sets' background is one binary pattern under a whole-pixel shift, which such
a baseline removes exactly. So a Stage 1 number on the swarm sets is read beside the
baseline's, and that method is a baseline, not a Stage 1. (Source: the originating
project's record of that measurement; the file is not in the package.)

**The layered sets.** New synthetic scenes were built that a non-learned baseline
does not solve: a grey-level terrain, semi-transparent cloud layers crossing it at
their own velocities, point targets on curved and reversing paths with a
brightness set against the terrain's variation, and hot pixels and
single-frame cosmic-ray hits. A second version added scenes whose line of sight follows
one target, with the pointing path given to a method beside the volume. The
scenes are split by index into validation, training and test parts, and
the test part is read once. The training chips were then enlarged twice,
the second time with new scenes cut only as chips. `docs/data.md`.

**The front end.** Before anything was trained on the layered scenes, a non-learned
front end was built and scored beside the non-learned baselines: correct
the one-pixel artifacts, register the frames to the ground (the motion with
the least travel over a scene, after the pointing path is undone), and
subtract a median over time (A1) or a predictor fitted to each scene (A3 to
A5). Without cloud, A1 detected nearly every visible target-frame at one false
positive per frame; under one or two cloud layers every method variant detected far
fewer. Its A1 and A3 residuals were written as datasets.
`docs/front_end.md`.

**Track-before-detect.** A non-learned stage (the component named track integration)
that sums a residual along the paths a target could take, scored on the validation
scenes and on two test sets and frozen. It raised what the residual alone detected under
cloud, and it set a number a learned stage on the same scenes has to beat.
Stage 3 does not use it. `docs/track_integration.md`.

**Stage 3 on chips.** The same volumetric U-Net was trained on 128 x 128 x 64
chips of the layered scenes as a single-channel model on each input in turn (the raw chip, the A1
residual, the A3 residual), each scored beside a non-learned baseline on its own
input. Checkpoints were chosen on recall over the validation chips, not on
validation loss, and each model's threshold was frozen there. More training
chips helped, a warm restart with exponential learning-rate decay (33 750
optimizer steps) helped, and one model given the raw
chip and both residuals with their valid masks did better than each
single-channel model. That model, `segmenter_m3_t10_c2_ep135`, became Stage 3's
weights. At its frozen threshold it detected 0.9011 of the counted visible
target-frames on the validation chips and 0.8984 on the test chips,
read once
(`docs/results_data/stage3/handoff_0033_ws6-p6-3_reserved-chips/tables_reserved.md`,
row `M | full`). `docs/segmenter.md`.

**This package.** It carries all of that, without weights, for a site where
the first work is to train Stage 3 on real scenes with injected targets. For
that, the path from a provided scene set to a trained and scored Stage 3 was
written down from the code and run end to end on synthetic stand-ins with targets
faster than any training set here: a checker for a scene set, the front end
skipping a scene it cannot align, training chips for the `raw` input configuration cut
without residuals, and run tooling for long jobs. `docs/external_scenes.md`,
`scripts/run/README.md`.

## What the history means for you

- **Do not reopen pure Mamba, early temporal collapse, or hand-built motion
  features** without new evidence; each failed for a recorded reason.
- **Do not judge Stage 1 in isolation.** Stage 1-only metrics looked alarming
  (40% of the cells of target-absent scenes predicted positive) until the system measurement showed the
  classifier absorbs them. Measure changes end to end.
- **Checkpoint selection failed twice on validation loss**: it saved weak
  epochs in v0, and it is why the earlier segmenter's saved weights,
  `segmenter_volseg_ep19`, score val Dice 0.391 while the same run reached
  0.8985 at an epoch whose weights were not saved. Stage 3's trainer saves
  checkpoints every few intervals and chooses on validation-set recall. Select on the
  metric you care about, and save the trajectory.
- **Score a non-learned baseline before a learned stage.** A baseline with nothing
  fitted solved the swarm sets as well as Stage 1 did, and this was found
  after the Stage 1 arc. On new scenes, and above all on scenes with injected
  targets, score the non-learned baselines first: a model can learn what the
  scene construction leaves rather than the target.
- **Single seeds mislead** for Stage 1 training on hard (binary) labels (the same
  config converged to two distinct solutions).
- **Names are historical.** The Stage 1 factory is `build_segmenter_v0_7`
  because Stage 1 began as a segmentation network; the older factories stay
  in `gate/model.py` for provenance. The segmenter was once called the
  "Stage 2 segmenter"; Stage 2 is now the classifier and the segmenter is
  Stage 3. Packages use role names (`gate`, `classifier`, `segmenter`).
- Scales: 256² (Phase A to Day 1), 128² (v0 to v0.9), 1024² (v0.7 - v0.8),
  512x512 (from the Stage 1 diagnostic on; every shipped Stage 1 and
  classifier number); Stage 3 on 128 x 128 x 64 chips cut from 512 x 512 x 64 layered
  scenes.

The full experimental record lives in the originating repository.
