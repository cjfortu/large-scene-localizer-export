# Limitations and open work

**What this is.** What is known to be wrong, missing, or unmeasured in the package, and
the candidate pieces of work that answer it. Each item says what is wrong, the evidence
with the file it is read from, and the next step where one is known. Words this page
uses in a project sense (stage, cell, chip, front end, residual, target and group,
target-frame, followed target, the training sets T1, T4, and T10, the raw region and
`a1_and_a3`, target-present and target-absent, smoke test) are defined in
[the glossary](glossary.md).

**State.** Stage 1 (the region-proposal model; the record's "gate") and Stage 2 (the
classifier) are measured end to end on
synthetic 512x512 swarm scenes. Stage 3 is the segmenter `segmenter_m3_t10_c2_ep135`
(`checkpoints/segmenter_m3_t10_c2_ep135.json`), trained and measured on 128x128x64 chips
of synthetic layered scenes with the front end's A1 and A3 residuals as inputs
(`docs/segmenter.md`). It is not integrated behind Stage 1 and the classifier. The
package ships manifests and no weight file, so every model is retrained from its config
before any item below can start. Every scene any model has seen is synthetic.

Where a number's file is in the originating project and not in the package, the item
says so. Files named `docs/results_data/...` are in the package.

## Candidate work

Not opened; no spec exists for any of them. The order is not a recommendation.

### C1. Integrate Stage 3 behind Stage 1 and the classifier

**Missing.** No code passes the chips the classifier accepts to Stage 3, and there is no
end-to-end segmentation number on whole scenes. Stage 3 is not a chip-only model: for
each chip it reads the raw chip and the front end's A1 and A3 residuals with their valid
masks (`localizer.segmenter.chip_data`). So the pipeline must run the front end
(`localizer.gate.pointed_front_end`, with the scene's pointing path) over the whole scene
and cut the residuals at each accepted chip's cell, as `scripts/data/cut_residual_chips.py`
does for the chip sets. A scene the front end refuses (C8) has no residuals; for
such a scene only a `raw` input configuration, which reads the chip alone, can run. The pipeline code
fixes the 4 x 4 grid of 128 px chips over 512 px scenes (`NCHIP = 4` in
`src/localizer/pipeline/system_eval.py`).

**Next.** Define the end-to-end metric first (Stage 3 detections over accepted chips, with
the chips Stage 1 or the classifier missed counted as misses), then extend
`localizer.pipeline`. The threshold in the Stage 3 manifest belongs to those weights and
those inputs; a retrained model freezes its own.

### C2. Retrain the classifier on crops of large scenes

**Wrong.** The classifier was trained on whole 128x128 scenes and runs in the pipeline on
128x128 crops of 512x512 scenes (off-centre, cut at an edge, sparse or clustered targets).
Of the 213 target groups Stage 1 and the classifier miss, 186 are false negatives at the classifier and
27 are Stage 1 misses (`system_with_classifier` in `checkpoints/gate_A_stem2_bs1_ep42.json`).
168 of the 213 missed groups span a single chip (the per-target file behind that manifest
entry, in the originating project and not in the package).

**Next.** Retrain or fine-tune on crops cut as the pipeline cuts them (Stage 1's 4 x 4
grid of 128 px chips over 512x512 scenes, with chips Stage 1 proposes that hold no
target as negatives). Save the weights and the per-sample validation predictions.
Re-measure recall and false detections with `lsl-per-target-recall` and
`lsl-system-eval`. Recovering half of the false negatives at the classifier (93 groups) would put
group-level recall at about 0.97, (3930 + 93) / 4143.

### C3. Measure recall per mover

**Unmeasured.** Every pipeline number counts a target as a 3D connected group of the
ground-truth mask. Crossing or touching tracks merge, so a group of several movers counts as
detected when one chip of it is detected. Per-mover recall could be lower than the 0.9486
group-level recall (3930 of 4143; `checkpoints/gate_A_stem2_bs1_ep42.json`). The swarm
generator knows each mover's track and does not save it. Decide whether the unit is the
mover or the group, then measure it. Stage 3's own recall is of counted visible
target-frames, per target, and is not affected.

### C4. 1024x1024 end to end

**Unmeasured.** Every pipeline number is at 512x512. The Stage 1 architecture runs at
1024x1024 and was trained there in earlier rounds, but the shipped Stage 1 model was
never evaluated end to end at that size, its inference memory and time there are unmeasured,
the pipeline fixes the cell grid of a 512x512 scene (`NCHIP = 4`), and training the shipped Stage 1
architecture at 1024x1024 took 31.82 GiB of GPU memory in its one measurement (file in
the originating project). Treat 1024x1024 as a system question: end-to-end recall with a
classifier matched to the crops, and any Stage 1 model selected on end-to-end recall (Stage 1 -> classifier).

### C5. A next Stage 1 decoder round

**Not reached.** At 512x512, replicate padding, a stride-1 stem and a cell-focal loss did
not bring Stage 1's per-cell miss rate under 1 percent with fewer than 25 percent of
absent cells predicted positive; the best was a 2.2 percent miss rate at 41.5 percent
predicted positive (per-cell rescore of the ladder's runs L2 and L3, file in the
originating project). The
indicated intervention is a full-resolution U-Net decoder carrying the cell-focal max-pool loss
and the head's bias initialization of `configs/gate/ladder_L3.yaml`. The stride-1 stem
collapses after about epoch 3, for a reason not understood, so use early stopping. Stage 1
training does not repeat itself from run to run ("Carried from the earlier package" below), so judge an
experimental condition on repeated runs with different seeds. Lower priority while the
classifier absorbs Stage 1's false positives.

### C6. A dataset that a register-and-subtract baseline does not solve (done)

Done before the package was built: the layered sets of `docs/data.md`, which add
terrain, moving cloud layers, sensor motion and followed targets (in a target-following
scene, the target the line of sight follows) to what the swarm sets hold. `docs/data.md` says why they were made.

### C7. Stage 3's weak spots on the synthetic scenes

Stage 3's weak spots on the synthetic scenes are targets under two cloud layers, faint
targets, and followed targets ("Stage 3's weak spots" below has what is known, what each
intervention gave, and what was not tried). The synthetic test chips (the record's "reserved"
chips, indices 2400 to 2999) have been used for the
shipped Stage 3 model: they were read once, with its weights and threshold frozen. Any further work on these weak spots
starts with a new test set, generated with a seed or index range no model has seen,
and compares each change over repeated runs with different seeds.

### C8. A front end over a moving window of frames

**Missing.** The front end lines every frame of a scene up to one reference frame and
needs ground that every frame shares: after the pointing path's whole-pixel shifts, one
64 px seed tile (`coarse_tile_px` in `configs/gate/terrain_alignment.yaml`). A
target-following scene whose line of sight travels more than the frame's side less 64 px is refused, and
gets no A1 or A3 residual. On synthetic stand-ins with straight targets: 1 of 8
target-following scenes refused at 3 to 5 px/frame over 96 frames of 512x512, and 6 of 8 at 8 to 10
px/frame over 64 frames of 512x512. The files are under
`docs/results_data/external_scenes/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/`:
the checker's counts in `checker/512x512x96.txt` and `checker/512x512x64_fast.txt`, the
target-following scenes in each set's `make_<set>/stand_in_summary.json`, and the front end's
refusals in `walk_<set>/front_end.jsonl`. `docs/external_scenes.md`
section 6.6 gives the arithmetic: for a followed target at `v` px/frame the share refused
depends on the frame's side, the frame count and `v`. A front end that lines frames up
over a moving window of them, each window with ground of its own, would not have this
limit. None exists. Count the refusals on the real collections with
`scripts/data/check_scene_set.py` (item `pointing.reach`) before planning around it.

## Stage 3's weak spots

Stage 3 is the model `segmenter_m3_t10_c2_ep135` (M; `docs/segmenter.md`).
What is known about where it misses, what each change tried gave, and what
was not tried. Test figures are M's at its frozen `T_1` (logit 6.3; `T_1` is
the operating threshold at 1 false positive per scene-frame) over the raw
region (an evaluation region: the voxels a metric is computed over) on chips
2400 to 2999, read once; validation figures are on chips 0 to 599, which
selected the checkpoint and the threshold. Files are under
`docs/results_data/stage3/`; `tables_reserved.md` is
`handoff_0033_ws6-p6-3_reserved-chips/tables_reserved.md`, which gives the
validation figure in brackets beside each test one.

**The test chips have been used for this model.** Chips 2400 to 2999 of the
layered chip sets were scored once, with M's weights, threshold, and scorer
frozen. Any further choice for Stage 3 (other weights, another threshold, a
design change) needs a new test set: new scenes generated at indices no
set has used, by the same scripts, and set aside unread until that choice is
frozen. Reading chips 2400 to 2999 again for a choice would make them
validation chips.

1. **Two cloud layers.** M detects 0.8246 of counted visible target-frames
   under two layers on the test chips, against 0.9912 with no cloud and
   0.9181 under one; its macro-averaged recall over chips, each at its
   per-chip `T_1`, there is 0.7558
   (`tables_reserved.md` sections 1 and 2). It also makes most of its
   false positives there: 1.583 per 16 chip-frames under two layers against
   0.160 with none. Every change that helped at all helped most under two
   layers: on the validation chips, micro-averaged recall over `a1_and_a3`, two layers
   went 0.7010 (`a3_t10`), 0.7315 (`a3_t10_c2`), 0.7902 (`m3_t10`), 0.8120
   (M), while all chips went 0.8415, 0.8602, 0.8922, 0.9050
   (`handoff_brief_0018_ws6_result_figures/F1_development_by_input.csv`;
   `handoff_0029_ws6-p6-2e_m3-t10-close/report_first_report.md`).

2. **Faint targets.** On the test chips M detects 0.208 of target-frames
   under 2 sigma of the target's own peak signal and 0.510 at 2 to 4 sigma,
   against 0.892 at 4 to 8 and 0.983 at 8 or more (`tables_reserved.md`).
   The faint bands climbed with each change on the validation chips: under
   2 sigma 0.106, 0.166, 0.215 and at 2 to 4 sigma 0.342, 0.415, 0.482 for
   `a3_t10_c2`, `m3_t10`, M over `a1_and_a3`
   (`handoff_brief_0018_ws6_result_figures/F2_by_target_light.csv`).
   Whether a target under 2 sigma can be detected at one false positive per 16
   chip-frames by any model given 64 frames is not known; nothing here bounds
   it.

3. **Followed targets.** The followed target of a target-following scene reads 0.892
   on the test chips against 0.928 on the validation chips, while the
   other targets read 0.899 on both (`tables_reserved.md`, "By the target's
   light"). It is the largest departure in M's rows and one population of
   one set of chips. T10 holds few such chips: 0.139 of its target-present
   chips of target-following scenes hold the followed target, against 0.590
   and 0.532 of the validation and test chips (the CSV of
   `docs/figures/stage3_F9_what_the_chips_are.png` is in the originating
   project). The trainer can oversample chips that an index column names
   (`oversample_column`, `oversample_factor` in
   `localizer.segmenter.chip_train`), and
   `configs/segmenter/chips_a3_t10_f4.yaml` draws chips that hold the
   followed target 4 times as often; it was never run. The remedy is
   built and untested.

4. **The generalization gap.** Macro-averaged chip recall at per-chip `T_1` on the training chips 600 to
   2399 minus that on the validation chips is 0.025 for M, 0.056 under two
   layers (`handoff_0031_ws6-p6-2f_m3c2-close/train_training_side.md`). A
   warm restart widened it a little (0.023 to 0.025 for the 5-channel
   early-fusion model, 0.008 to 0.017 for A3; same file); the larger training sets
   narrowed it (A3: 0.130 for T1, 0.032 for T4, 0.008 for T10;
   `handoff_brief_0018_ws6_result_figures/F5_development_against_training.csv`).
   M's checkpoint-selection statistic moved by 0.0025 over its saved
   checkpoints of intervals 85 to 150 (an interval is 225 optimizer steps,
   the unit the trainer calls an epoch; 0.8474 to 0.8499;
   `handoff_0031_ws6-p6-2f_m3c2-close/dev_m3_t10_c2_choose.md`): the run had
   flattened.

5. **One run of everything.** No model was trained twice. M was selected
   over its runner-up by 0.8499 against 0.8498 (`dev_m3_t10_c2_choose.md`),
   and no difference between two models has been set against a repeated run
   with another seed. Averaging a second model's logits in moved micro-averaged
   recall by 0.014 (the first run's 5-channel early-fusion model alone 0.8922;
   with `a3_t10_c2` 0.9060) and three more by 0.019 (0.9115), over `a1_and_a3`
   on the validation chips
   (`handoff_0029_ws6-p6-2e_m3-t10-close/means_tables.md`), which is also a
   measure of how much one run leaves undecided.

6. **The single-channel models' thresholds carried less well than M's.** At
   their frozen `T_1` the raw and A1 models made 0.648 and 0.748 false
   positives per 16 chip-frames on the test chips where they were set for 1,
   and read 0.7757 and 0.8060 against 0.7922 and 0.8245 on the validation
   chips. M's split-level `T_1` on the test chips came out at 6.3, its frozen
   value (`tables_reserved.md` sections 1 and 3).

7. **What each change gave**, on the validation chips, micro-averaged recall over
   `a1_and_a3` unless named:
   - the three inputs in one model: 0.8415 (`a3_t10`) to 0.8922 (`m3_t10`);
   - a warm restart at 1e-3: A3 0.8415 to 0.8602, the 5-channel early-fusion
     model 0.8922 to 0.9050 (all four from `F1_development_by_input.csv`);
     restarted at 1e-4, A3 read 0.8529
     (`handoff_0029_ws6-p6-2e_m3-t10-close/report_first_report.md`);
   - T10 in place of T4, each input over its own evaluation region: macro-averaged chip recall
     0.012 to 0.016 higher, micro-averaged recall level for raw and A3 and 0.016
     higher for A1 (`docs/segmenter.md`, "What each training set gave", with
     its files);
   - A3 in place of raw as a single input: 0.8415 against 0.7977;
   - an ensemble by logit averaging of the first run's 5-channel early-fusion
     model with single-channel models: 0.9060 to 0.9115 (`means_tables.md`), at
     two to four forward passes per chip. No ensemble that includes M was scored, and only
     E3 (no early-fusion model in it) was scored on the test chips.

8. **What was not tried.**
   - A wider model: `nfeats` above 32. The scorer builds
     `VolumetricUNet(32, ...)` and would need a change to score one.
   - A second warm restart of M.
   - Followed targets oversampled (item 3).
   - `m2_t10` (`configs/segmenter/chips_m2_t10.yaml`, the raw chip and A3
     without A1), which would say whether the A1 input is needed.
   - A mean of several runs of M with different seeds.
   - A different loss, or another `pos_weight` than 641.146.
   - A window longer than 64 frames.
   - More training scenes than T10's.

A workstream on these spots needs, before anything else: the new test
set above; repeated runs with different seeds of whatever it compares, since
the differences left to find are the size of what one run leaves undecided;
and, if one can be had, a bound on what is findable under 2 sigma and under
two cloud layers, so that it knows whether it is short of a better model or
of signal.

## What no one has measured

- **Targets faster than 2.0 px/frame.** Every model was trained and scored on targets
  whose mean speed is 0.25 to 1.5 px/frame with an instantaneous cap of 2.0 px/frame
  (`targets` in `configs/data/layered_512_v2.yaml`). The stand-ins of
  `docs/external_scenes.md` section 11 have targets at 3 to 10 px/frame, but their
  training runs are smoke tests (the real commands on a tiny input) of two intervals of
  4 optimizer steps on 16 scenes: they show that the path runs and measure nothing.
- **Real backgrounds.** No model has seen a real scene. Whether the front end's
  alignment, which keeps the motion with the least travel over a scene, finds the
  terrain on real collections is unknown (`docs/external_scenes.md` section 9).
- **Scenes of another size.** Stage 3 was trained and measured on 128 px chips of
  512x512x64 scenes only. Stand-ins of 384x384x64, 640x640x64, 512x512x48 and 512x512x96
  went through the path as smoke tests and measure nothing.
- **How many target-following scenes of a real collection the front end refuses.** It depends on
  the frame's size, the frame count and the followed target's speed (C8).
- **How exact a real line-of-sight record is,** and whether real collections rotate or
  change scale over a scene. The front end models translation only. On the 8
  target-following scenes of a synthetic stand-in, a drift reaching 16 px or a jitter of 2 px a frame made
  2 of them fail to align (`docs/external_scenes.md` section 4, which names the file).
- **Stage 3 training on an x86-64 GPU beyond a smoke test.** Stage 3 was trained on GB10
  training nodes (NVIDIA GB10, aarch64). On an x86-64 GPU it has run one smoke test, at
  this package's validation: the five-channel input configuration at batch 8, 33 steps
  on stand-in chips, on a 24 GB RTX PRO 5000, every interval's loss finite and 16.75 GiB
  allocated at the peak, 0.79 to 0.82 s an optimizer step with its data loading
  (`docs/environment.md`, "GPU memory: what fits where"). The validations of the two
  previous builds of this release ran the same smoke on the same GPU with the same
  losses and peak. A full
  run, a repeated run with another seed, and any figure of detection on such a GPU are
  not measured.
- **The run tooling on GPUs other than one.** `scripts/run/` has met one real GPU, the
  RTX PRO 5000 of the validation, and read its name, memory and index correctly
  (`docs/runbook.md`, section R). A GB10, an A100 and an H200 have not met it; its
  reading of each GPU type is to be checked on first use.
- **RHEL.** No part of the package has run on RHEL. The development workstation and the
  training nodes run other Linux distributions (`docs/environment.md`).

## Known gaps in the Stage 3 path

`docs/external_scenes.md` section 10 has each with its evidence and what a provided set
has to do about it. In short:

- **The trainer takes its validation chips as one index range.** `dev_indices` in
  `configs/segmenter/chips_*.yaml` is an inclusive `(lo, hi)`, and every input
  configuration but `raw` reads a residual for every validation chip in it. A validation
  scene the front end refused must fall outside a residual input configuration's range:
  number the validation scenes so that it does, or give that input configuration a
  shorter range. A list in place of the range is a change under `src/localizer/` that
  has not been made. The `raw` input configuration is not affected.
- **A refused scene is lost to every input configuration with a residual input.** The
  `raw` input configuration keeps it: its training chips are cut with `--no-residuals`.
- **No non-learned baseline scores a chip of a refused scene,** since the baselines read
  the residuals. The `raw` model does, over the whole chip, when it is scored without
  `--common-region` and `--regions`; that number is over every voxel of the chip and is
  not comparable with the baselines', which are over their common evaluation region. On a
  synthetic stand-in this ran on the two refused validation chips and gave each a
  per-chip line over all 1 048 576 voxels
  (`docs/results_data/external_scenes/handoff_0037_ws7-p7-2_documents-and-kit/note2_item1_raw_on_refused_scenes/per_chip.jsonl`).
- **The split is by index ranges.** Number scenes by collection, so that injections into
  one collection never fall on both sides of a split.

## Carried from the earlier package, still true

- **Stage 1 training converges to one of two distinct solutions.** Two runs of
  the shipped Stage 1 config on the same node and software converged to different ones: the shipped Stage 1 model misses 5.2
  percent of cells (per-cell recall 0.9485) and predicts positive 40.2 percent of absent
  cells (`percell_rescore_k1` in `checkpoints/gate_A_stem2_bs1_ep42.json`); its repeat run
  missed 28.4 percent and predicted positive 15.3 percent (file in the originating
  project). Both runs used seed 0 and, by the record, started from the same initial
  weights with the same sample order, so the seed is not the cause. Stage 1 training on
  the GPU is not bit-reproducible: two identical runs first differ in the step-1 backward
  pass. With torch's deterministic settings on, the source that remains is the Mamba
  selective-scan backward kernel; this was measured over the first 300 steps, on one node
  (`docs/results.md`, section 7.2). How often each of the two solutions is reached has
  not been measured, and no run has shown that this drift is what separates them. Run at
  least three seeds an experimental condition; the cell-focal loss of L3 is less exposed.
- **Stage 1's false-positive rate is high on the border ring.** About 45 percent of the
  shipped Stage 1 model's false-positive cells on target-absent scenes are the outer ring of its
  8 x 8 grid, an effect of zero padding and the stride-2 stem (file in the originating
  project). Replicate padding made it predict positive more, not less. A fix is optional while the
  classifier absorbs those false positives.
- **Checkpoints carry no metadata.** A weight file is a bare `state_dict`; its identity
  is `safetensors_sha256` in its manifest under `checkpoints/`. Verify every file by hash
  (`docs/runbook.md`, step 3). The trainers write PyTorch `.pth` or `.pt` files;
  `scripts/checkpoints/to_safetensors.py` converts one and checks the round trip, and the
  loaders accept both. Stage 1's stride-2 stem keys (`down1.down.*`) do not load into a
  stride-1 build.
- **The Stage 1 trainer's selection metrics are loose.** `cluster_recall` and `recall@K`
  credit a proposal near a target among the top K, which is near trivial once Stage 1
  predicts positive, and `abs_pos_frac` is a voxel fraction, not a count of proposals. The shipped
  Stage 1 model was chosen on them. Choose a Stage 1 model on end-to-end recall, Stage 1 ->
  classifier (`lsl-per-target-recall`).
- **Fixed shapes.** The classifier takes only 128x128x64 chips (its head is sized for
  them). The pipeline evaluation assumes 512x512 scenes of 64 frames. Stage 3's model
  needs a frame count and a chip side that are multiples of 16, and its chip configs and
  scorer assume a 4 x 4 grid of 128 px chips unless told otherwise
  (`docs/external_scenes.md` section 7).
- **Environment gaps.** Stage 1's fused Mamba kernels do not build on Windows. Tier 1
  compiles them locally for a fixed list of GPU architectures, and if they fail to
  import Stage 1 falls back to the slow reference with no error; check `MAMBA_BACKEND`.
  Stage 1 training on the reference Mamba needs 33.4 GiB at 512x512 and ran out of memory at
  about 21.4 GiB on a 24 GB card (file in the originating project). The Stage 3 path needs
  none of the compiled kernels. `docs/environment.md` has the tiers and what has not been
  tried.
- **Synthetic data only.** The swarm sets are 2 x 2 px movers in a uniform swarm with no
  sensor model, cloud, parallax or jitter. The layered sets add terrain, up to two moving
  cloud layers, sensor drift and jitter, hot pixels, and scenes that follow a target
  (`configs/data/layered_512_v2.yaml`). Neither is a real background.
