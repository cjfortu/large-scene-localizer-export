# External scenes: what a scene set must hold

This page is the contract between a set of scenes made outside this repository (real
collections with injected [targets](glossary.md), say) and the code that carries a scene to a trained
and scored [Stage 3](glossary.md) model. It was written by reading the code of that path, not its
design documents: every statement names the module, function, config key, or file and
line that makes it true, and says whether the code checks it (raises with a message) or
relies on it (runs on and gives a wrong number). `scripts/data/check_scene_set.py`
checks a set against this page; each of its messages names an item of this page in
square brackets, for example `[pointing.record]`.

`<data_root>` below is the folder named by the environment variable `LSL_DATA_ROOT`,
under which the scripts resolve dataset names. A scene set is one folder under it.

## 1. The path

One scene goes through these steps. Each later step reads what an earlier one wrote and,
in several places, the scene set itself again.

1. **Check.** `python scripts/data/check_scene_set.py --data-dir <data_root>/<set>`
   (section 8). Reads every file of every scene; writes nothing.
2. **Front-end [residuals](glossary.md).** `python scripts/data/write_front_end_residuals.py
   --data-dir <data_root>/<set> --indices 0-N --residual-out <data_root>/<set>_residual
   --residual-commit <commit> --frozen-commit <commit> --workers 8 --log <run>/front_end.jsonl`.
   For each scene it reads the volume, the mask, the record and the pointing file
   (`score_pointed_front_ends._load`), runs the [front end](glossary.md) with the pointing path in front
   (`localizer.gate.pointed_front_end.run_pointed_arms`: artifact correction in `sensor_artifacts`,
   alignment in `terrain_alignment`, method variant A1 in `registered_median`, method variant A3 in
   `scene_predictor`, configs `configs/gate/*.yaml`), and writes
   `data_a1/<stem>.npy` and `data_a3/<stem>.npy` (float16 `(T, H, W)`, read-noise sigma,
   0 where the variant has no residual) and `front_end/<stem>.npz` (the measured shifts, where
   each variant has a residual, the pointing path it was given). A scene the front end refuses
   (section 6.6) gets no files and a log line with `"refused": true` and the reason; the
   writer goes on to the next scene, lists the refused scenes at the end, and exits 1
   unless `--allow-refusals` is given. Any other error stops it.
3. **Chips.** A chip is one cell of a square grid over the scene, all frames.
   - One chip per scene, chip index = scene index:
     `python scripts/data/cut_layered_chips.py --config configs/data/layered_128_v2.yaml
     --source-dir <data_root>/<set> --out-dir <data_root>/<chip set>`
     (`localizer.synth.layered_chips`). Reads the volume, the mask, the record and the
     pointing file; writes the same four files per chip, cropped, and a chip record.
   - Their residual chips: `python scripts/data/cut_residual_chips.py --scenes
     <residual set> --chips <chip set> --out <residual chip set> --indices 0-N --commit
     <commit>`. Reads the residual set of step 2 and the chip records; not the scenes. A
     chip whose scene has no residual record (a refused scene) is left out, logged and
     counted; `--check` reports it and checks that it has no residual file.
   - Many chips per scene (every occupied cell and one empty one), with new chip indices:
     `python scripts/data/cut_training_chips.py cut ...` with
     `configs/data/layered_v2_train_128.yaml`. With `--residual-dir` it reads the scene
     set and the residual set of step 2 together and leaves out, and counts, a scene with
     no residual record. With `--no-residuals` it reads no residual set and writes only
     the chip set, every scene included: the training set of the `raw` input configuration, whose model
     reads no residual. The chips of a scene are the same files either way. The
     subcommands `check`, `block-files`, `promote-record`, `close` and `smoke`, and
     `scripts/data/check_training_chips.py index`, take the same flag and refuse an index
     range cut the other way.
4. **Class balance.** `python scripts/segmenter/pos_weight.py --indices <train range>
   --chips <chip set> --residuals <residual chip set> --configs <arm configs> --out
   <run>/pos_weight.json`. Counts ground-truth voxels in the training chips' masks and writes
   `pos_weight` into the configs of the input configurations. By default it also reads the A1 and A3 residual
   chips to report the balance over their valid voxels; with `--no-residuals` it reads
   no residual chip and writes the same value, for a chip set that has none.
5. **Training.** `python scripts/segmenter/train_chips.py --config
   configs/segmenter/chips_raw.yaml` (`localizer.segmenter.chip_train`, inputs from
   `localizer.segmenter.chip_data`). Reads chips, masks and, for every input configuration but `raw`,
   residual chips.
6. **Scoring.** `python scripts/segmenter/score_chips.py`: without `--checkpoint` it
   scores the non-learned baselines (R0, R1, R2 on the raw chip; N_A1, N_A3 on the residual
   chips); with `--checkpoint` and `--arm` it scores a model. It reads the chip set, the
   residual chip set and, through `--scenes-dir`, the scene set's records. The non-learned
   baselines read residual chips, so a chip whose scene was refused is left out of their
   `--indices`. A model is scored over the baselines' common evaluation region with
   `--common-region` and `--regions` (their output folders), or, with neither, over its own
   evaluation region; the `raw` model's is every voxel of the chip, so it scores a chip whose
   scene was refused (section 10). `--frames-per-rate` and `--reserved-range` set the
   rate behind the thresholds and the guarded index range (sections 6.7 and 7).
   `python scripts/data/score_layered_chips.py --chip-dir <chip set> --source-dir <set> --out <file>`
   counts a one-chip-per-scene chip set by label, mode and layer count and checks that
   every chip equals its scene's crop.

## 2. The scene set folder

```
<data_root>/<set>/
  data_all/vid{idx}_{label}.npy          the volume
  label_msk/vid{idx}_{label}_mask.npy    the truth mask
  pointing/vid{idx}_{label}.npy          the pointing path
  scene_meta/vid{idx}_{label}.npz        the scene record
```

- **Names** (`set.names`). `idx` is a decimal integer >= 0 and `label` is `1` when the
  scene holds a visible target and `0` when it holds none. The four names are built by
  `localizer.synth.layered.scene_paths` and `pointing_path`. The label is read from the
  record's file name (`write_front_end_residuals.py:224-228`,
  `layered_chips.source_label`), never from the record's own `label` field.
- **One record per index** (`set.index`). The residual writer and the cutters look an
  index up with `scene_meta/vid{idx}_*.npz` and raise on zero or two matches.
- **No gaps** (`set.index`). Without `--stop`, `cut_layered_chips.py` counts the records
  and cuts `range(0, count)` (`layered_chips.py:601`), so a missing index stops it there
  with `FileNotFoundError`. The chip loader takes inclusive index ranges and raises on any
  index of the range that the chip set lacks (`chip_data.chip_stems`).
- **The dataset name.** Every record's `config_json` carries a `dataset` name. The
  one-chip cutter refuses a scene whose name is not its config's `source_dataset`
  (`layered_chips.cut_chip`), and the training-chip cutter one not in `source_datasets`.
  The one-chip cutter's default source folder is `<data_root>/<source_dataset>`, so the
  folder is named as the dataset.
- **One size for the set.** Every scene has the same `T`, `H`, `W`: a batch stacks chips,
  and the cell grid and the model are set once per run.
- `dataset_metadata.json` and `SHA256SUMS`, which the generated layered sets carry, are
  read by no step of the path. A set may leave them out.

## 3. The files of a scene

| Item | File | Type | Axes | Units and values | Read by |
|---|---|---|---|---|---|
| `file.volume` | `data_all/vid{idx}_{label}.npy` | uint16 | `(T, H, W)`: frame, row, column | sensor counts; the read noise in counts sets every input's unit (section 6.4) | residual writer (`score_front_ends._load`); `layered_chips.cut_chip`; `cut_training_chips.cut_scene`; the chip loader and the scorer read its crops |
| `file.mask` | `label_msk/vid{idx}_{label}_mask.npy` | uint8 | `(T, H, W)`, the volume's | 255 where a target is visible, else 0 | residual writer (loaded, not used); cutters (occupancy, labels); chip loader (ground truth); `pos_weight.py` |
| `file.pointing` | `pointing/vid{idx}_{label}.npy` | float64 | `(T, 2)`: frame, (row, col) | px; section 4 | residual writer (`pointed_front_end.check_pointing`, `measure_shifts`); cutters copy it byte for byte into each chip |
| `file.record` | `scene_meta/vid{idx}_{label}.npz` | `.npz` of named arrays, no pickled objects | section 5 | section 5 | residual writer; cutters; scorer (`--scenes-dir`) |

What the code checks and what it relies on, by item:

- `volume.dtype`, `volume.shape`. No step checks the type. The front end accepts any real
  type and raises on a non-finite voxel (`terrain_alignment._as_volume`,
  `registered_median.as_volume`); the raw chip input (`chip_data.raw_input`) accepts any
  type and passes a NaN on into the model. The cutters check that volume and mask are one
  3D shape. Nothing checks that axis 0 is time.
- `volume.saturated`. The generator raises rather than clip. A real volume may hold
  clipped voxels at 65535; nothing on the path treats them apart.
- `mask.dtype`, `mask.values`. Every reader takes a voxel as ground truth when it is nonzero:
  `layered_chips.cell_occupancy` (`layered_chips.py:217`), the chip loader
  (`chip_data.py:348`), `pos_weight.class_balance`. Neither type nor values are checked.
  The contract fixes uint8 with values 0 and 255, which is what the generator writes, so
  that a soft mask or a mask of class codes is refused by the checker instead of being
  read as ground truth wherever it is nonzero.
- `mask.label`. Checked by the cutters: a scene labelled 1 with no nonzero mask voxel, or
  labelled 0 with one, raises (`layered_chips.choose_cell`,
  `cut_training_chips.plan_cells`).
- `mask.truth_list`. Relied on. The model learns the mask; the scorer decides which
  [target-frames](glossary.md) are visible from the record's ground-truth list (section 5). The two must name
  the same voxels.

## 4. The pointing file

A provided set needs a converter from its line-of-sight record to this file, so this
section is exact.

**What it is.** `pointing/vid{idx}_{label}.npy`, float64, shape `(T, 2)`. Row `t` belongs
to frame `t` of the volume (axis 0). Column 0 is rows, column 1 is columns, both in the
sensor's pixels; sub-pixel values are expected. The value `p(t)` is how far the line of
sight has moved over the ground since frame 0, measured in frame-0 pixels along the
frame's row and column axes: the ground that frame `t` shows at pixel `y` is the ground
that frame 0 shows at pixel `y + p(t)`. In the generator,
`p(t) = g_k(t) - g_k(0)`, the path over the ground of the followed target (the target the
line of sight follows) (`localizer.synth.layered.apply_following`), and every scene content the optics see is
displaced by `-p(t)` in the frame (`layered.py` module docstring, step 1:
`d_terr(t) = v_res t + j(t) - p(t)`; `fields.render_window` returns
`F(y - shift)`, the field moved by `+shift`).

**Which way a positive value moves the scene.** A positive `p(t)` moves the scene's
content toward smaller indices: a positive row value moves the content up (to lower
rows), a positive column value moves it left (to lower columns). A ground feature at
pixel `x` in frame 0 is at `x - (p(t) - p(0))` in frame `t`, give or take what the sensor
did not correct (the generator's residual drift and jitter, at most a few px over a
scene).

**The reference frame.** The front end takes the path relative to the alignment's
reference frame, `reference_frame: middle` in `configs/gate/terrain_alignment.yaml`,
which is frame `T // 2` (`TerrainAlignmentConfig.reference_index`; frame 32 of 64). The
shift the path implies for frame `t` is `d_t = -(p(t) - p(T // 2))`
(`pointed_front_end.pointing_shifts`), with the shift convention
`frame_t(y) ~= ref(y - d_t)`. Only differences of `p` enter, so a constant offset in the
file changes nothing; the generator writes `p(0) = (0, 0)`.

**What the front end does with it** (`pointed_front_end.measure_shifts`). It rounds
`d_t` to whole pixels, cuts every frame to the ground that all frames share after those
whole-pixel shifts (`common_ground`), and measures on the cut frames what the path left:
its fraction of a pixel, the residual drift and the jitter. The frames are then registered
by the sum. The front end models translation only: a rotation about the line of sight or
a change of scale between frames is not represented anywhere on the path.

**A scene that follows nothing** holds a file of zeros, `(T, 2)` float64. The file must
exist for every scene: the residual writer loads it (`score_pointed_front_ends._load`)
and the cutters copy it. The record's `mode` is `ground_stabilized`. A generator scene in
`tracked` mode that is target-absent (label 0) follows a target that was then left out: its path
is not zero and its `followed_target` is -1.

**What is checked** (`pointed_front_end.check_pointing` and `_load`):

| Item | Rule | Checked by the code |
|---|---|---|
| `pointing.shape` | `(T, 2)` | raises |
| `pointing.dtype` | float64; any integer or float type is cast to float64 | raises on bool or a non-numeric type; casts others (the checker warns) |
| `pointing.values` | finite | raises |
| `pointing.record` | equal, element for element, to the record's `los_displacement_px` | raises (`score_pointed_front_ends.py:139`) |
| `pointing.reach` | after the whole-pixel shifts, every frame shares at least one seed tile of ground, `coarse_tile_px` = 64 px on each side | raises (`common_ground`, `terrain_alignment.tile_grid`) |
| `pointing.mode` | zero in a `ground_stabilized` scene, moving in a `tracked` one | not checked: the front end uses the path whatever `mode` says (the checker warns) |
| sign, units, axes | as above | relied on: a path of the wrong sign, in other units, or with its columns swapped runs and registers the frames wrongly |

**A worked example.** `T = 4`, the line of sight follows a target that moves down one
row a frame over the ground:

```
p = [[0, 0], [1, 0], [2, 0], [3, 0]]      # (row, col) px, one row per frame
```

A ground feature at (row 100, col 50) in frame 0 is at row 99, 98, 97 (col 50) in
frames 1, 2, 3. The reference frame is `T // 2 = 2`, and
`d = -(p - p[2]) = [[2, 0], [1, 0], [0, 0], [-1, 0]]`: frame 0 at row 100 is the
reference frame at row `100 - 2 = 98`, where frame 2 shows the feature.

**The convention checked on real scenes.** On target-following scenes `vid78_1` and `vid41_1` of
`layered_v2_512x512x64` (rate-tracked pointing, no cloud), with frame 0 against frame 63 compared over
their overlap after a whole-pixel shift by the rounded path:

| Scene | `p(63)`, px | frame 0 at `y` vs frame 63 at `y - p(63)` | at `y + p(63)` | no shift |
|---|---|---|---|---|
| `vid78_1` | (-64.123, 38.511) | 113.1 counts RMS (7.07 sigma) | 337.0 (21.06 sigma) | 322.0 (20.13 sigma) |
| `vid41_1` | (42.585, -16.106) | 35.9 counts RMS (2.25 sigma) | 236.6 (14.79 sigma) | 212.2 (13.26 sigma) |

What is left at the right sign is the path's rounding (0.49 px in columns for `vid78_1`,
whose 38.511 px rounds to 39, on a terrain several sigma deep), the residual drift and
the jitter. The front end's own alignment (`pointed_front_end.measure_shifts`, shipped
`terrain_alignment.yaml`) against the record's terrain displacement, RMS over the 64
frames: 0.0020 px (`vid78_1`) and 0.0025 px (`vid41_1`) with the path; 41.223 px and
34.870 px with the path negated; 19.521 px and 0.008 px with a zero path. In both scenes
the record holds `terrain_displacement_px + los_displacement_px -
residual_displacement_px = 0` to 3.6e-15 px. Every number of this paragraph and the table
above is in
`docs/results_data/external_scenes/handoff_0035_ws7-p7-1_external-scenes-and-run-tooling/pointing_sign_check.txt`.

**A path in error.** A real line-of-sight record will not be exact to the pixel as the
generator's is. `scripts/data/probe_pointing_error.py` runs the front end's alignment on
the target-following scenes of a set with the exact path, with no path, and with the path
corrupted three ways (`configs/data/stand_in_pointing_error.yaml`: a constant offset, a
drift that grows linearly to its size at the last frame, and jitter drawn anew each
frame, each at two sizes, along a 30 degree direction). Its measure is the RMS, over the
frames and with the mean removed, of the measured shifts against the record's terrain
displacement (`score_front_ends._shift_error`); a scene counts as aligned under 1 px.
On the 8 target-following scenes of the 512 x 512 x 64 stand-in of section 11 (targets on
straight paths at 3 to 5 px/frame):

| Path given | Aligned, of 8 | RMS error, px |
|---|---|---|
| exact | 8 | 0.003 to 0.116 |
| none | 0 | 68.1 to 93.2 |
| constant offset of 2 px or 16 px | 8, 8 | equal to the exact path's |
| drift reaching 2 px | 8 | 0.003 to 0.141 |
| drift reaching 16 px | 6 | 3.05 and 15.47 in the two that failed |
| jitter, 0.5 px std a frame | 8 | 0.003 to 0.170 |
| jitter, 2 px std a frame | 6 | 2.28 and 15.46 in the two that failed |

Read from the rows of the eight `tracked` scenes, columns `case`, `aligned` and `rms_px`,
of
`docs/results_data/external_scenes/handoff_0035_ws7-p7-1_external-scenes-and-run-tooling/pointing_error_512x512x64/pointing_error.csv`.

A constant offset changes nothing because only differences of the path enter. Drift and
jitter of a few pixels are mostly taken up by the alignment's own measurement of what the
path leaves; at 16 px of drift or 2 px of jitter a frame some scenes fail. This is what
was seen on a handful of synthetic scenes, not a tolerance: measure it on real scenes
with a known path before trusting a converter.

## 5. The scene record

`scene_meta/vid{idx}_{label}.npz`, loaded with `allow_pickle=False`
(`localizer.synth.layered.load_scene_record`): strings must be NumPy unicode arrays, not
objects. Every field below is read with `record[key]`, so **a record without any one of
them fails** the step named, with a `KeyError` (item `record.field`). None is optional.
What differs is what the value feeds: the last column says which values only feed a
breakdown or a diagnostic, and what to write when the value is not known.

Shapes: `T` frames, `N` targets, `M` ground-truth entries, `K` hot pixels, `Q` single-frame
cosmic-ray hits (one pixel bright in one frame, a sensor artifact). Positions are `(row, col)` px in the frame's own pixels, pixel centres at integers.

| Field | Type, shape | Read by | Without a true value |
|---|---|---|---|
| `los_displacement_px` | float `(T, 2)` px | residual writer (`score_pointed_front_ends._load`), held equal to the pointing file | fails unless equal to the pointing file: write a copy of it |
| `terrain_displacement_px` | float `(T, 2)` px, the terrain's displacement in the frame | residual writer's log (`score_front_ends._shift_error`, `write_front_end_residuals.py:89`); scorer's R2 shift error | diagnostics only: `alignment_error_px` in the log and R2's shift error measure against it. Write the best estimate there is (`-p(t)` if nothing better); zeros make the checker warn (`record.terrain_displacement`) |
| `mode` | unicode scalar, `ground_stabilized` or `tracked` | residual writer's log; `layered_chips.choose_cell` (raises on another value) and `chip_record`; scorer's `groups_by_mode` (raises on another value) | the one-chip cutter's cell rule and the by-mode breakdown. Static overhead collections are `ground_stabilized`, rate-tracked ones `tracked` |
| `n_layers` | int scalar | residual writer's log; `layered_chips.chip_record`; scorer's subsets | the by-layer breakdown only; a value outside 0, 1, 2 is counted in the scorer's "all" subsets only (`record.n_layers`, a warning). Unknown: -1 |
| `followed_target` | int scalar, -1 or a target index in `[0, N)` | `layered_chips.followed_target_cell` and `chip_record` (`holds_followed`); scorer's breakdown by followed target; the trainer's `oversample_column: holds_followed` | the one-chip cutter's rule for the followed target's cell, the breakdown by followed target and the oversampling. Unknown or none: -1 |
| `config_json` | unicode scalar, a JSON object with `dataset` (str) and `image_size` (`[H, W]`) | `layered_chips.cut_chip` and `cut_training_chips._scene_dataset` (`dataset`, raise on a mismatch); `score_chips.scene_shape_of` (`image_size`) | fails without `dataset`. Without `image_size` the scorer assumes a 512 x 512 scene (`--scene-px`), which misplaces its edge margin on a scene of another size (`record.image_size`) |
| `read_noise_counts` | float scalar, counts | `score_chips._chip_head`: raises unless equal to `configs/gate/front_end_arms.yaml` | the sensor's read noise (section 6.4) |
| `target_pos_image` | float `(N, T, 2)` px | `layered_chips.chip_record`; scorer (`score_front_ends._truth`) | essential: the scorer counts a detection as a true positive only within `--match-radius-px` 2.0 px of it. A ground-truth voxel must lie within 4.0 px of its target's position (`record.truth_position`; the generator's largest is 2.41 px over the 225 target-present scenes among scenes 0 to 299 of `layered_v2_512x512x64`, a measurement stated in the comment of `configs/data/scene_contract.yaml` and kept in no result file) |
| `truth_t`, `truth_y`, `truth_x`, `truth_target` | int `(M,)` each | `layered_chips.followed_target_cell` and `chip_record`; scorer (`_truth`: a target-frame is visible when the list holds it) | essential. One entry per (target, voxel) where that target's own rendered signal reaches the ground-truth threshold; a voxel two targets share is listed for each. Their union must be the mask's nonzero voxels (`mask.truth_list`), inside the scene (`record.truth`), empty exactly when the label is 0 (`record.label`) |
| `target_peak_sigma` | float `(N,)`, read-noise sigma | scorer (`_truth`: a target-frame's peak signal is peak x transmittance) | the peak-signal breakdown only. Unknown: NaN, which falls in no peak-signal bin (`record.light`, a warning) |
| `target_transmittance` | float `(N, T)`, 0 to 1 | scorer, as above | the peak-signal breakdown only. Unknown: 1.0 |
| `target_mean_speed` | float `(N,)` px/frame | read by `score_front_ends._truth`; the chip scorer does not use it | nothing on this path. Write the injected speed |
| `hot_pixel_pos` | `(K, 2)` px | scorer (`_truth`: false positives by kind) | the by-kind breakdown only. Unknown: an empty `(0, 2)` array |
| `hit_t`, `hit_pos` | int `(Q,)`, `(Q, 2)` px | scorer, as above | the by-kind breakdown only. Unknown: empty arrays |

The generator writes some fifty more fields (the cloud layers, the jitter, the target
paths' kinds and spans, `idx`, `label`, `followed_anchor_px`, `follow_fallback`, the
realized values). No step of this path reads them. If `idx` or `label` is present it
should equal the file name's (`record.name`, a warning only).

## 6. What the code assumes about a scene

### 6.1 Frame count and scene size

- **T = 64, H = W = 512.** Set by `n_frames` and `image_size` in
  `configs/data/layered_512_v2.yaml`; the rest of the path takes the size from the files.
- **T is a multiple of 16, and so is the chip side.** `VolumetricUNet`
  (`src/localizer/segmenter/model.py`) halves each axis four times and its decoder
  concatenates with the encoder's skips. Not checked by name: another size fails inside
  torch with a size mismatch.
- **T >= 16.** `min_template_frames: 16` in `configs/gate/terrain_alignment.yaml` raises
  below it (`terrain_alignment.py:867`); `min_valid_frames: 16` in
  `configs/gate/registered_median.yaml` leaves method variant A1 without a residual below it.
- **The scene is square and the cell grid tiles it.** `cells_per_side * chip_px` must
  equal `H` and `W`: checked, `layered_chips.check_grid` raises.
- **H and W hold one alignment seed tile**, `coarse_tile_px: 64`: checked,
  `terrain_alignment.tile_grid` raises.
- **The scorer knows the scene size** from `config_json`'s `image_size`, else from
  `--scene-px` (default 512): relied on; `check_chip` raises only when a chip's origin
  falls outside the assumed scene.

### 6.2 Chip size and occupancy

- **Chips are 128 px cells of a 4 x 4 grid**: `cells_per_side: 4`, `chip_px: 128` in
  `configs/data/layered_128_v2.yaml` (one chip per scene) and
  `configs/data/layered_v2_train_128.yaml` (training chips).
- **A cell is occupied** when the scene's mask holds a nonzero voxel in it in any frame
  (`layered_chips.cell_occupancy`). The one-chip cutter takes, for a present scene, an
  occupied cell (the followed target's cell with probability `followed_cell_probability:
  0.5` in a target-following scene); for an absent scene, any cell. The training-chip cutter takes
  every occupied cell and one empty cell of a present scene, and one cell of an absent
  scene; a training chip's label is 1 exactly when its own mask holds a ground-truth voxel.
  Checked: a present scene with no occupied cell and an absent scene with one raise.

### 6.3 The ground-truth mask

- uint8, 0 or 255, the volume's shape: relied on, any nonzero value is ground truth (section 3).
- It must agree with the record's ground-truth list: relied on (section 3, `mask.truth_list`).
- In the generator a voxel is ground truth where one target's own rendered signal, after cloud, PSF and
  pixel and before noise, is at least `truth_threshold_sigma: 1.0` read-noise sigma
  (`configs/data/layered_512_v2.yaml`). An injection decides its own rule; it is what the
  model learns to detect.

### 6.4 The read noise, which sets every input's unit

- **16 counts.** Held in `read_noise_counts` of `configs/gate/front_end_arms.yaml`,
  `one_frame_contrast.yaml`, `registered_median.yaml`, `sensor_artifacts.yaml`,
  `terrain_alignment.yaml`, and of every `configs/segmenter/chips_*.yaml`.
- **The raw input** is `(counts - median of the chip's voxels) / read_noise_counts`,
  float32, nothing clipped (`chip_data.raw_input`, `chip_data.py:273-274`), with the value
  in the input configuration's config.
- **A residual** is stored as `residual counts / read_noise_counts`, float16
  (`residual_dataset.encode_residual`), with `front_end_arms.yaml`'s value, and the
  scorer multiplies it back by the same value.
- **Checked:** the scorer raises when a scene record's `read_noise_counts` differs from
  `front_end_arms.yaml`'s (`score_chips.py:912`). **Relied on:** that the configs agree
  with each other and with the sensor; nothing compares the trainer's value with the
  record's, and the residual writer does not read the record's value at all.

### 6.5 The pointing path of a target-following scene

Section 4. Checked: shape, type, finite values, equality with the record, shared ground.
Relied on: sign, units, axis order, translation only.

### 6.6 The range of shifts the alignment searches

The seed stage measures each 64 px tile (`coarse_tile_px`) against a template by phase
correlation, whose peak is read within half a tile, +/-32 px
(`terrain_alignment.py:662-663` wraps anything farther). The least-travel rule then
takes, of the motions a scene holds, the one that moves least over the scene, which
reads "the sensor's own motion is already removed". With the pointing path in front only
what the path leaves is measured (its fraction of a pixel, the residual drift, the
jitter). Nothing checks that what is left is within reach: a scene whose remaining motion
exceeds it, or whose least-travel motion is not the terrain, gets wrong shifts with no
error. On `vid78_1` (section 4) a zero path left 19.521 px of RMS error
(`pointing_sign_check.txt`, section 4).

The path also has to leave ground that every frame shares. Each frame is moved by the
pointing path's shift rounded to whole pixels and cut to the window all frames cover
(`pointed_front_end.common_ground`); the alignment then needs one 64 px seed tile
(`coarse_tile_px`) and one 32 px refinement tile (`fine_tile_px`) of that window along
both axes (`terrain_alignment.tile_grid`). Along an axis the window is the frame's side
less the line of sight's travel along it. A followed target moving at `v` px/frame at an
angle `theta` from the nearer axis moves the line of sight about `(T - 1) * v *
cos(theta)` px along that axis over `T` frames, so on a frame of side `S` the scene is
refused when that exceeds `S - 64`. For headings drawn uniformly, the share of target-following
scenes refused is `arccos((S - 64) / ((T - 1) v)) / (pi / 4)` once `(T - 1) v` exceeds
`S - 64`: on 512 x 512 x 64 scenes, 0.61 at 8 px/frame, 0.84 at 9 and 0.99 at 10; at
10.1 px/frame and above, every target-following scene (the arithmetic of this paragraph, not a
measurement). A scene that follows nothing has a zero path and is never refused this
way. The checker reports such a scene as `FAIL [pointing.reach ...]`.

Two stand-ins (section 11) show it. The files named are under
`docs/results_data/external_scenes/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/`.

- **512 x 512 x 96, targets at 3 to 5 px/frame**: one target-following scene of 8 refused (scene
  7, whose line of sight moved 465 px along the rows, leaving 47 x 510 px of shared
  ground; its line `"refused": true` in `walk_512x512x96/front_end.jsonl`). The checker
  failed that scene and passed the other 15 (`checker/512x512x96.txt`); the set's 8
  target-following scenes are counted in `make_512x512x96/stand_in_summary.json`.
- **512 x 512 x 64, targets at 8 to 10 px/frame**
  (`configs/data/stand_in_512x512x64_fast.yaml`): 6 target-following scenes of 8 refused (0, 2,
  7, 9, 11, 13). The checker failed 6 of the 16 scenes (`checker/512x512x64_fast.txt`;
  its per-scene report, which names these six, holds a path and is in the originating
  project only), and the residual writer refused the five of them it was given (0, 2, 7, 9, 11; scene 13
  is in the test range and the end-to-end run does not read it), each with its line in
  `walk_512x512x64_fast/front_end.jsonl`. Averaged over the speeds 8 to 10 the arithmetic
  expects about 0.83 of them. The two kept, scenes 4 and 14, had about 65 and 73 px of
  shared ground along their narrower axis: 512 px less the line of sight's travel, 446.6
  and 438.6 px (`los_extent_px` in `make_512x512x64_fast/stand_in_summary.json`).

A refused scene has no A1 or A3 residual. The `raw` input configuration needs none and keeps it
(section 1, step 3).

### 6.7 The split by index

- **The label** of a generator scene follows its index (absent when
  `idx % absent_modulo == 3`, `absent_modulo: 4` in `configs/data/layered_512_v2.yaml`,
  `layered.scene_label`). No later step uses that rule: they read the label from the file
  name.
- **Validation 0 to 599, training 600 to 2399, test 2400 to 2999**, held in:
  `train_indices: [600, 2399]` and `dev_indices: [0, 599]` of
  `configs/segmenter/chips_*.yaml`; `excluded_index_ranges: [[0, 600], [2400, 3000]]`,
  `block_a: [600, 2400]` and `block_b: [3000, 6000]` of
  `configs/data/layered_v2_train_128.yaml` (checked: `cut_training_chips.check_index`
  raises on a scene in an excluded range or in neither Block A nor Block B); the scorer's
  `--reserved-range`, default `2400 3000` (`scripts/segmenter/score_chips.py`, checked:
  a chip in the range raises without `--reserved-once`; give another set's test range
  here);
  the default `--indices 600-2399` of `scripts/segmenter/pos_weight.py:122`.
- **Relied on:** the trainer checks neither that its training and validation ranges are
  disjoint nor that they avoid the test range. The code splits by index alone, so
  scenes from one real collection must be numbered so that they fall in one range.

### 6.8 Names

- The four folders and the name patterns of section 2, fixed in
  `localizer.synth.layered.scene_paths` and `pointing_path` (`layered.py:1360-1376`).
- A chip set's names must match `^vid(\d+)_([01])$` (`chip_data.py:149`,
  `score_layered_chips.py:62`); the chip loader raises on any other name in `data_all/`.

## 7. Sizes and names fixed in the code

These stop, or silently change, the path for a set of another size, frame count, split
or naming. Values in a config are changed by copying the config; the rest are in code.

| Where | What | Effect on another set |
|---|---|---|
| `scripts/segmenter/score_chips.py` | `--reserved-range` default `2400 3000` | another split passes its own test range |
| `scripts/segmenter/score_chips.py` | `--frames-per-rate` default 16 (sixteen 128 px cells tile a 512 px scene) | the rate behind `T_1` is one false positive per scene-frame when the value equals the scene's cell count; the summary records both (`scene_grids`) and the scorer logs a plain line when they differ |
| `scripts/segmenter/score_chips.py:145`, `:148` | `MODES`, `LAYER_GROUPS = ("0", "1", "2")` | another mode name raises in the summary; another layer count loses its subset |
| `scripts/segmenter/score_chips.py:2324` | `--scene-px` default 512 | used when a record has no `image_size` |
| `scripts/segmenter/score_chips.py:189-191` | default set names `layered_v2_128x128x64`, `layered_v2_residual_128x128x64`, `layered_v2_512x512x64` | pass `--chips-dir`, `--residual-dir`, `--scenes-dir` |
| `scripts/segmenter/pos_weight.py:122-124` | defaults `--indices 600-2399`, `--chips layered_v2_128x128x64`, `--residuals layered_v2_residual_128x128x64` | pass all three |
| `src/localizer/segmenter/model.py` | four 2x poolings | `T` and the chip side must be multiples of 16; not checked by name |
| `src/localizer/synth/layered.py:1360-1376` | folder names and `vid{idx}_{label}` | the only naming the path reads |
| `src/localizer/segmenter/chip_data.py:149`, `scripts/data/score_layered_chips.py:62` | `^vid(\d+)_([01])$` | labels other than 0 and 1 are refused |
| `scripts/data/write_front_end_residuals.py:224-228` | label = the second `_`-separated part of the record's name | a name with another `_` is misread |
| `src/localizer/synth/layered_chips.py:601` | default `--stop` = the number of records | a gap in the indices stops the cut |
| `configs/gate/terrain_alignment.yaml` | `coarse_tile_px: 64`, `min_template_frames: 16`, `reference_frame: middle` | scenes under 64 px or 16 frames fail |
| `configs/gate/registered_median.yaml` | `min_valid_frames: 16` | method variant A1 needs 16 frames over a pixel |
| `configs/data/layered_128_v2.yaml`, `layered_v2_train_128.yaml` | `cells_per_side: 4`, `chip_px: 128`; the index ranges of Block A and Block B, and excluded ranges | a scene of another side needs its own chip config |
| every config of section 6.4 | `read_noise_counts: 16.0` | another sensor needs every one changed |
| `scripts/data/score_layered_chips.py:58` | `DEFAULT_FEW_TRUTH_VOXELS = 64`, one a frame over 64 frames | a report threshold; `--few-truth-voxels` |

## 8. Checking a set

```
python scripts/data/check_scene_set.py --data-dir <data_root>/<set> [--indices 0-99]
    [--frames T] [--size H W] [--chip-config <yaml>] [--alignment-config <yaml>]
    [--median-config <yaml>] [--front-end-config <yaml>] [--read-noise-counts <counts>]
    [--volume-dtypes uint16 ...] [--truth-radius-px 4.0] [--dataset-name <name>]
    [--headers-only] [--workers N] [--json-out <file>] [--quiet]
```

The checker reads the contract's values from the configs the path reads, as
`configs/data/scene_contract.yaml` names them: `T` and `H x W` from the generator config,
the cell grid from `configs/data/layered_128_v2.yaml`, the seed tile, the fewest frames
and the reference frame from the alignment and median configs, and the read noise from
`configs/gate/front_end_arms.yaml`. Each flag replaces one. It opens every file
read-only, reads `.npy` headers through a memory map, loads records and pointing files
whole (a few kB to 180 kB), and reads whole volumes and masks only for the value checks
(`volume.values`, `volume.saturated`, `mask.values`, `mask.label`, `mask.truth_list`),
which `--headers-only` leaves out.

It prints one line per finding, `<stem> <FAIL|WARN> [<item>: <contract words>]
<message>`, set-level findings under the scope `set`, and a summary line. A `FAIL` is
anything a later step raises on or reads into a wrong number; a `WARN` loses a breakdown
or a diagnostic, or departs from a convention no step reads. The exit status is 1 when
anything fails, else 0. Set-level checks: the layout and names, the indices, the
dataset name, whether the contract's own size can pass the model, the alignment and the
cell grid (`set.frames`, `set.size`), and whether every config of section 6.4 holds the
contract's read noise (`set.read_noise_configs`).

On scenes 0 to 99 of `layered_v2_512x512x64` it reported 100 scenes clean, exit 0, in
4.7 s with one worker reading every volume and mask, on the development workstation with
the set on a local disk
(`docs/results_data/external_scenes/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/checker_real/layered_v2_512x512x64_0-99.txt`).

## 9. Open questions

These are expectations written before any real collection went through the path.

1. **Speed.** Every model in this package was trained and scored on targets whose mean speed is 0.25
   to 1.5 px/frame with an instantaneous cap of 2.0 px/frame, most on curved paths
   (`targets` in `configs/data/layered_512_v2.yaml`). A target at `v` px/frame crosses a
   128 px chip in `128 / v` frames, so a fast target sits in any one chip for part of the
   64 frames and in several chips over a scene. What that does to the count of occupied
   cells, to the class balance and so to `pos_weight` is to be measured on the injected
   set before a run. On the stand-ins of section 11 (straight paths, a few scenes each)
   `pos_weight` came out at 1204 to 1863 with targets at 3 to 5 px/frame, and at 2683.02
   for the `raw` input configuration and 2712.38 for the five-channel early-fusion input configuration with targets at 8 to 10
   px/frame, against the 641 to 689 of the synthetic training sets; the stand-ins are too
   small for the value to mean more than that the synthetic sets' value is no guide. The
   stand-ins' values are `every_voxel.pos_weight` in the files `walk_*/pos_weight*.json`
   under the two folders `handoff_0035_...` and `handoff_0036_...` of
   `docs/results_data/external_scenes/` (README there).
2. **The class balance is measured, not carried.** Run `scripts/segmenter/pos_weight.py`
   on the injected training chips. The values in the shipped configs (641.146 in
   `configs/segmenter/chips_raw.yaml`, measured on the first training chip set,
   `docs/results_data/external_scenes/handoff_0019_ws6-p6-1_stage3-chip-code-and-references/pos_weight.json`;
   688.938 for the larger training set, in the comment of
   `configs/segmenter/chips_m3_t10_c2.yaml`, whose record is in the originating project
   and not in the package) belong to the synthetic scenes.
3. **The read noise sets every input's unit** (section 6.4). The real sensor's read noise
   in counts must be known or estimated and written into every config of section 6.4;
   the checker's `--read-noise-counts` then shows any config left behind.
4. **A target-following scene needs its pointing path.** The front end is given the path and
   nothing else beside the volume. The rate-tracked collections come with a record of the
   line of sight, so a converter can write the file of section 4; how exact that record
   is, and whether the collections rotate or change scale over a scene, is not known
   from the package. Where a record is too coarse, method variants A1 and A3 are not available for those scenes
   and the `raw` input configuration is, with the gaps of section 10.
5. **The front end was chosen on synthetic scenes.** Its alignment keeps the motion with
   the least travel over a scene (section 6.6), which assumes the sensor's own motion is
   already removed. Whether real collections meet that is unknown. The `raw` input configuration depends
   on none of it and is the first input configuration to train.
6. **Injection and ground truth.** The scorer's breakdowns (by a target's peak signal in read-noise
   sigma, by mode, by cloud-layer count, followed target or not) read fields of the record
   (section 5). The injection writes the fields it can and the placeholders of section 5
   for the rest; every field must be present.
7. **Scenes from one collection.** The code splits by index (section 6.7). Two injections
   into one real collection must not fall on both sides of a split, so the numbering has
   to follow the collections.

## 10. What does not work yet

Found by running stand-in sets end to end through every step of section 1 (section 11), and by
reading the code. Each is listed with where it is and what a provided set has to do about
it.

- **A scene whose frames share too little ground has no A1 or A3 residual.** The front
  end refuses it (section 6.6); the residual writer skips it, and the chip cutters that
  read residuals leave it out. The `raw` input configuration's training chips, cut with `--no-residuals`,
  keep it. On fast rate-tracked collections the early-fusion input configuration can lose most target-following
  scenes (section 11). A front end that registers frames over a moving window of them
  would not have this limit; none exists in this package.
- **The trainer takes its validation chips as one range, and an input configuration with residual channels needs a
  residual for every chip in it.** `dev_indices` in `configs/segmenter/chips_*.yaml`
  (`localizer.segmenter.chip_train`) is an inclusive `(lo, hi)`, and the chip loader reads
  each chip's residual record for any input configuration but `raw`. With a validation scene refused,
  the early-fusion input configuration's range has to leave it out: number validation scenes so the
  refused ones fall outside the range, or give that input configuration a shorter range, as the end-to-end run of
  section 11 does. The `raw` input configuration is not affected.
- **The non-learned baselines need residuals, so they score no chip of a refused scene.**
  `scripts/segmenter/score_chips.py` without `--checkpoint` reads the A1 and A3 residual
  chips, so a validation chip whose scene was refused is left out of its `--indices`
  (the end-to-end run does). Their common evaluation region, which `--common-region` and `--regions` hand to a
  model, exists only for the chips they scored, so a model scored over it scores no
  refused chip either.
- **The `raw` model scores a refused scene's chip over the whole chip, and that number
  stands alone.** Give the scorer the `raw` checkpoint with `--arm raw`, the validation
  chips refused scenes included in `--indices`, and neither `--common-region` nor
  `--regions`. It then scores every voxel of each chip and reads no residual. A chip of a
  refused scene, which has no residual file, gets a per-chip line in `per_chip.jsonl` that
  holds `common_region: null`; under the model, `common: null`, `voxels_common: null` and
  no `regions` key; and the histogram of the model's candidate detections, the target-frame values, and
  the voxel counts (`voxels`) over the whole chip, 64 x 128 x 128 = 1 048 576 voxels. A
  chip that has residuals gets the same whole-chip values it gets when scored over the
  common evaluation region; only the common-region and region fields differ. `--summarize` on such
  lines writes the summary over each model's own evaluation region, every voxel for `raw`,
  and no table over the common evaluation region. These numbers are over the whole chip, and the
  baselines' are over their common evaluation region, which on the stand-in's two scored chips
  covered 587 253 and 584 864 of the 1 048 576 voxels; the two are not set side by side.
  No non-learned baseline can score a refused chip at all. On the fast stand-in of section 11
  it ran on all four validation chips, about 1 s a chip on a CPU (section 11).
- **The record must carry the line-of-sight displacement as well as the pointing file.**
  `score_pointed_front_ends._load` (line 139), which the residual writer uses, raises
  unless the record's `los_displacement_px` equals the pointing file element for element.
  A converter writes both.
- **The chip cutters need the dataset name in the record.** `config_json["dataset"]`
  must be present and match the chip config's `source_dataset`
  (`localizer.synth.layered_chips`, line 388; `cut_training_chips.py`, line 461).
- **Ground truth that a real scene does not have is still read as a key by the scorer.**
  `hot_pixel_pos`, `hit_t` and `hit_pos` must be present; write the empty placeholders of
  section 5. The residual writer does not need `terrain_displacement_px` or `n_layers`:
  without them it writes the same residuals and logs `null` for the alignment error and
  the layer count.
- **The split is by index ranges.** There is no split by a list of scenes; number the
  scenes by collection so that each collection falls in one range (section 6.7).

## 11. The stand-in and its end-to-end run

A stand-in is a few synthetic scenes made to differ from the synthetic training sets the
way a provided set is expected to: the scene set holds only the four files of section 3
and no `dataset_metadata.json`; every target moves in a straight line at 3 to 5 px/frame,
faster than the 2.0 px/frame cap of the training sets; half the scenes follow a target.
It is made by the layered generator from `configs/data/stand_in_512x512x64.yaml` (16
scenes; validation 0 to 3, training 4 to 11, test 12 to 15 by
`configs/data/stand_in_train_chips.yaml`), in other sizes and frame counts from
`configs/data/stand_in_variants.yaml`, and with targets at 8 to 10 px/frame from
`configs/data/stand_in_512x512x64_fast.yaml` (pass `--variants
configs/data/stand_in_variants.yaml` for the speed floor):

```
python scripts/data/make_stand_in_scenes.py --config configs/data/stand_in_512x512x64.yaml \
    --variants configs/data/stand_in_variants.yaml \
    --out-dir <scratch>/stand_in_512x512x64 --run-dir <scratch>/make_512x512x64 --workers 8
python scripts/data/check_scene_set.py --data-dir <scratch>/stand_in_512x512x64 \
    --chip-config configs/data/stand_in_chips.yaml
python scripts/data/walk_stand_in.py --scene-dir <scratch>/stand_in_512x512x64 \
    --out-dir <scratch>/walk_512x512x64 --workers 8
python scripts/data/probe_pointing_error.py --scene-dir <scratch>/stand_in_512x512x64 \
    --out-dir <scratch>/pointing_error_512x512x64 --workers 8
```

`walk_stand_in.py` runs the steps of section 1 in order (front end, scene and residual
chips, training chips, `pos_weight`, a two-interval CPU training smoke test (the real command on a tiny input; two
intervals of 8 chips at batch 2, 4 optimizer steps each) of the `raw` input configuration and
of the five-channel early-fusion `raw_a3_a1` input configuration from `configs/segmenter/stand_in_*.yaml`, the scorer
on both smokes, the non-learned baselines, the `raw` smoke on every validation chip, the
chip check), passes data and runs roots under
its own output folder to every step so none can reach a real set, stops at the first
failure, and writes one JSON line a step to `walk.jsonl`. A scene the front end refuses
does not stop it: the `raw` input configuration trains on chips cut without residuals from every
training scene, the early-fusion input configuration on chips of the scenes that have residuals, each input configuration
with `pos_weight` measured on its own chips, and the line `kept_scenes` records the
scenes each input configuration keeps. With a validation scene refused, the early-fusion input configuration's
validation range is cut to the longest run of validation scenes with residuals, and
the baselines and both smokes are scored on the validation chips that have residuals
(the line `refusals`). Then the step `score_raw_every_dev_chip` scores the `raw` smoke's
last weights on every validation chip, refused scenes included, with no common evaluation region
and no regions (section 10), into `scores/smoke_raw_every_dev_chip/`, and
`summarize_raw_every_dev_chip` writes its summary. The smoke shows the path runs; it says
nothing about how well anything detects.

On the development workstation's CPU, 8 cores, the end-to-end run's steps took 195 to 459 s a set in
all (the sum of `wall_seconds` over the lines of each end-to-end run's `walk.jsonl`, which holds
absolute paths and is in the originating project only). Every step ran on the 512 x 512 x 64, 384 x 384 x 64, 640 x 640 x 64 and 512 x
512 x 48 stand-ins with the code as shipped. The training smokes' losses were finite at
every interval in all of them and in the two end-to-end runs below (`walk_*/smoke_*_history.jsonl`
under the two `handoff_003*` folders of `docs/results_data/external_scenes/`).

| Stand-in | Target-following training scenes | Refused (training, validation) | `raw` input configuration keeps | Early-fusion input configuration keeps | Validation scored |
|---|---|---|---|---|---|
| 512 x 512 x 96, 3 to 5 px/frame | 4 of 8 | 7; none | 8 of 8 scenes, 92 chips | 7 of 8 (3 of 4 target-following), 91 chips | 0 to 3 |
| 512 x 512 x 64, 8 to 10 px/frame | 4 of 8 | 7, 9, 11; 0, 2 | 8 of 8 scenes, 92 chips | 5 of 8 (1 of 4 target-following), 74 chips | 1 and 3; the early-fusion input configuration trained with validation range 1 to 1 |

Under `docs/results_data/external_scenes/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/`:
the target-following scenes and the refusals are the `mode` and `"refused"` fields of
`walk_<set>/front_end.jsonl`; the chip counts are `every_voxel.chips` of
`walk_<set>/pos_weight_raw.json` and `pos_weight_raw_a3_a1.json`; on the fast set the
validation chips scored are the two chips of `walk_512x512x64_fast/summary_dev.md`. The
scenes each input configuration kept, the validation chips scored on the 96-frame set, and the
validation range are the lines `kept_scenes` and `refusals` of each end-to-end run's `walk.jsonl`,
in the originating project only.

**The `raw` smoke on every validation chip** (fast stand-in, 512 x 512 x 64, 8 to 10
px/frame). Its two-interval weights scored all four validation chips with no
`--common-region` and no `--regions`, and wrote a line for each of the 4 chips, 1.01 to
1.14 s a chip on the CPU.
Chips 0 and 2, whose scenes the front end refused and which have no residual file, each
got a per-chip line of the form section 10 describes, with `voxels.voxels` 1 048 576.
Chips 1 and 3 equal the end-to-end run's earlier lines, scored over the common evaluation region, in every
whole-chip field. The summary covers 4 chips and 79 counted visible target-frames, and
every recall in it is 0.000. A two-interval smoke is not expected to find anything; the run
shows only that the path scores a refused scene's chip. Files, under
`docs/results_data/external_scenes/handoff_0037_ws7-p7-2_documents-and-kit/note2_item1_raw_on_refused_scenes/`:
`per_chip.jsonl` (the four lines, with each chip's `seconds`), `model.json` (the weights
and input configuration), `summary_raw_all_dev.md` (the summary), and
`walk_smoke_raw_per_chip_common_region.jsonl` (chips 1 and 3 as the end-to-end run scored them over
the common evaluation region, whose `common_region.voxels` are 587 253 and 584 864).

**What the Stage 3 path needs installed.** The chip loader, the chip trainer, the chip
scorer, the front end's modules, and every script of section 1 import without the compiled
Mamba kernels (`mamba_ssm`, `causal_conv1d`) of Stage 1, the region-proposal model (the record's
"gate"), and without Stage 1's Mamba blocks;
`tests/segmenter/test_stage3_without_kernels.py` holds this, with the kernels blocked.
The path from a provided scene set to a trained and scored Stage 3 model therefore needs
a CUDA build of torch and the package's Python dependencies, and no compiled extension.
