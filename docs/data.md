# Data: the synthetic generators and the datasets

Words this page uses in a project sense (stage, front end, residual, chip, cell, target
and group, target-present and target-absent, target-following scene and followed target,
cosmic-ray hit, T1, T4, T10, Block A and Block B, smoke test) are defined where first used
and collected in [the glossary](glossary.md). A stage is one model or non-learned step of
the detection cascade.

**What this is.** Every number in this project was measured on synthetic data from two
generators. `localizer.synth.swarm` makes the swarm sets, on which the Stage 1
region-proposal model, the classifier and the first standalone segmenter were trained and measured.
`localizer.synth.layered` makes the layered sets, on which the front end
(`docs/front_end.md`; the non-learned preprocessing that suppresses background),
track-before-detect (`docs/track_integration.md`) and Stage 3
(`docs/segmenter.md`) were built and measured. No dataset ships. This page says how each
set regenerates, how to check you got the same scenes, and what was found when that was
tried. For a provided scene set of real collections, `docs/external_scenes.md` says what
the files must hold.

Numbers on this page are read from files under `docs/results_data/data/` and
`docs/results_data/front_end/`, copied unchanged from the originating project's record, or
from the generator configs under `configs/data/`. Where the file is in the originating
project and not in the package, the text says so. The swarm sections keep their sources in
HTML comments.

## Why there are two kinds of scene

The swarm sets' background is a dense swarm of identical 2 x 2 px squares moving with one
shared velocity. The renderer moves it by whole pixels, so the background is one binary
pattern under a whole-pixel shift. A baseline with no fitted parameter, which registers
consecutive frames by the integer shift of least mismatch and takes the AND of the frames
that saw each pixel as the background, removes it exactly. On the 300 validation scenes of
`multi_target_swarm_512x512x64` it left no background-subtracted voxel (a voxel its background removal left) on any of the 82 target-absent
scenes, every one of its 466,927 background-subtracted voxels on target-present scenes was a ground-truth voxel, and 4129 of
the 4143 targets (3D connected groups) showed at least one background-subtracted voxel. Behind the
classifier it reached a group-level recall of 0.9546 against the trained Stage 1 model's 0.9486 (these
results are in the originating project's record, not in the package). A number measured on
the swarm sets therefore says little about a background a simple non-learned baseline cannot remove.

The layered sets exist for that. Their background is a grey-level terrain with its own
point-like texture, seen through zero to two semi-transparent cloud layers that move at
their own velocities, with a residual drift and jitter left after the sensor's own motion
is removed. A target can be seen in one frame but told from the terrain only by its
motion. The non-learned baselines fail on them. On the front end's test scenes of
`layered_v2_512x512x64`, a one-frame contrast baseline (R0) has a median per-scene T_1 (the
score at one false positive per frame) of 47.4 sigma with no cloud, ground-stabilized, and a median over time registered by
its own whole-frame shifts (R2) 20.7 with no cloud, 173.4 with one cloud layer and 261.2
with two, where the front end's A1 on cloud-free scenes, whose residual is the noise, reads
4.5 (`docs/results_data/front_end/handoff_0012_ws3-p3-4_residual-sets/tables.md`; the scoring
is defined in `docs/front_end.md`).

## The layered generator

`localizer.synth.layered`, run by `scripts/data/generate_layered.py`, config
`configs/data/layered_512_v2.yaml`. Every value below is that config's; the comment on each
key there gives its reason.

**A frame**, built in the order light travels, for frame `t` of `T = 64`, `512 x 512` px:

1. A terrain field: a periodic random texture with a power-law spectrum (slope drawn from
   2.0 to 3.5, outer scale 64 to 512 px) plus sharp-edged regions holding 0.2 to 0.6 of its
   variance, contrast 5 to 20 sigma about a mean of 200 sigma. It is displaced by the
   residual drift plus the frame's jitter, less the line of sight (zero unless the scene
   follows a target).
2. Point targets at positions over the ground, displaced with the terrain.
3. Zero, one or two cloud layers, with probabilities 0.2, 0.4, 0.4, independent of the
   label. Each layer is rigid and moves at its own constant velocity, speed drawn from 0 to
   2.0 px/frame in a uniform direction, at least 0.25 px/frame from any other layer's
   velocity. A layer covers 0.15 to 0.5 of the field, has an optical depth at its 90th
   percentile of 3 to 6 (opaque cores, semi-transparent edges), and is 20 to 80 sigma
   brighter (with probability 0.75) or darker than the terrain mean. A layer with
   transmittance `A` and brightness `E` turns what is below it, `R`, into
   `R A + E (1 - A)`.
4. The optics: a Gaussian PSF of FWHM 2.0 px and integration over each pixel.
5. The sensor: 10 to 40 hot pixels a scene at 15 to 60 sigma, fixed on the sensor;
   single-frame cosmic-ray hits (one pixel bright in one frame), Poisson with a mean drawn from 0 to 1.5 a frame, at 15 to 60 sigma;
   read noise of 16 counts (1 sigma); quantization to `uint16` counts.

Brightness inside the generator is in read-noise sigma; the volume is in counts.
Extended fields are Fourier series displaced by exact phase ramps and composited above the
pixel grid, so a sub-pixel shift leaves no interpolation mark.

**Residual motion.** What the sensor did not correct: a constant drift of 0 to 0.05
px/frame, a jitter drawn per frame and axis with a standard deviation of 0.02 to 0.08 px,
and 0, 1 or 2 episodes a scene of 4 to 12 frames at 0.3 to 1.0 px.

**Targets.** Placed as the 512 x 512 swarm set places them (the `grf_cluster` sampler: a
Gaussian random field over the grid of 128 px sampler cells picks the occupied cells, 1 to 10
targets a cell). A target's peak, centred on a pixel in clear sky, is 0.9 to 2.1 times the scene's
terrain variation after the PSF, and at least 4.0 sigma. Its mean speed over the ground is
drawn from 0.25 to 1.5 px/frame and its instantaneous speed never exceeds 2.0 px/frame. Its
path is one of six kinds, drawn with these shares: straight with changing speed 0.20, arc
0.25, weave 0.15, zigzag 0.15, reversal 0.15, loop 0.10. Every track spans at least 8.0 px
in the terrain's frame, in each cloud layer's, and in a held sensor's. Cloud dims targets
as it dims the terrain.

**Two modes.** A scene is **ground-stabilized** or **target-following** (rate-tracked
pointing; the record's "tracked"), drawn per scene with probability 1/3 for
target-following, independently of the label and the cloud. In a target-following scene
the line of sight follows one target, the followed target, exactly: with `p(t)` the followed target's path over
the ground since frame 0, everything the optics see is displaced by `-p(t)`, so the
followed target stays where it started (moved only by the residual drift and jitter) and
the terrain slides under it along the reverse of its path. Hot pixels and cosmic-ray hits stay on the
sensor. The followed target is drawn among the targets that reach the ground-truth threshold. A
target-absent scene is target-following at the same rate, following a target drawn and then left out, so
moving terrain does not mean "a target is here".

**Ground truth and label.** A voxel is ground truth (255 in the mask) where one target's own rendered signal, after
cloud, PSF and pixel and before noise, is at least 1.0 read-noise sigma. A scene is absent
(label 0, no targets) when `idx % 4 == 3`.

**Files of a scene**, `vid{idx}_{label}`:

| Path | What it holds |
|---|---|
| `data_all/vid{idx}_{label}.npy` | `uint16` `(64, 512, 512)` counts |
| `label_msk/vid{idx}_{label}_mask.npy` | `uint8` `(64, 512, 512)`, 0 or 255 |
| `pointing/vid{idx}_{label}.npy` | `float64` `(64, 2)`, `p(t)` in px (row, col); zeros when ground-stabilized |
| `scene_meta/vid{idx}_{label}.npz` | the scene record: every drawn value, the motions, the cloud layers, each target's path, peak, transmittance and speed, the ground-truth list, the hot pixels and cosmic-ray hits, the mode and the followed target, and the resolved config |

A method is given the volume and the pointing file. The mask and the record are ground truth, read
only by scorers. The record's members are listed in the module docstring of
`localizer.synth.layered`.

**Seeds.** A scene depends on its index and `dataset_seed` and on nothing else:
`numpy.random.SeedSequence([dataset_seed, idx]).spawn(6)` gives the streams for terrain,
cloud, targets, sensor artifacts, sensor and tracking. Batch size, worker count and which
other scenes are generated beside it change nothing, so any single scene regenerates alone
from its index. `dataset_seed` is 20261125 (`configs/data/layered_512_v2.yaml`); the chip
cutters have their own seeds, `chip_seed` 20261126 (`configs/data/layered_128_v2.yaml`) and
`train_chip_seed` 20261201 (`configs/data/layered_v2_train_128.yaml`).

## The layered sets

| Dataset | Made by | Items | Size on disk |
|---|---|---|---|
| `layered_v2_512x512x64` | `generate_layered.py`, `configs/data/layered_512_v2.yaml` | 3000 scenes, four files each | 151,187,812,503 bytes |
| `layered_v2_128x128x64` | `cut_layered_chips.py`, `configs/data/layered_128_v2.yaml` | 3000 chips, chip `idx` cut from scene `idx` | 9,466,468,998 bytes |
| `layered_v2_residual_512x512x64` | `score_pointed_front_ends.py --pointing-only --residual-out` (or `write_front_end_residuals.py`) | A1 and A3 residuals and a record for each of the 3000 scenes | 201,388,677,953 bytes |
| `layered_v2_residual_128x128x64` | `cut_residual_chips.py` | the same residuals cut at the 3000 chips' cells | 12,612,727,546 bytes |
| `layered_v2_train_128x128x64` | `cut_training_chips.py`, `configs/data/layered_v2_train_128.yaml` | 31001 training chips, 124031 files listed | 97,873,978,495 bytes |
| `layered_v2_train_residual_128x128x64` | the same | their A1 and A3 residual chips, 93030 files listed | 130,352,361,433 bytes |

The chip and file counts of the two training sets are in
`docs/results_data/data/handoff_0022_ws4-p4-3_training-chip-sets/blocks/close/close.json`.
The byte totals are from the sets' own records and copy checks, which are in the
originating project and not in the package.

**`layered_v2_512x512x64`**: 2250 present and 750 absent scenes; 2025 ground-stabilized
and 975 target-following; 580, 1242 and 1178 with 0, 1 and 2 cloud layers. By mode and layers:
ground-stabilized 365, 853, 807; target-following 215, 389, 371 (summed from the scene counts
of each subset in `docs/results_data/front_end/handoff_0012_ws3-p3-4_residual-sets/tables.md`,
validation set and the front end's test set). Its hash list ships
(`docs/results_data/data/handoff_0010_ws4-p4-2_tracked-full-sets/SHA256SUMS_layered_v2_512x512x64`,
12000 lines: the volume, mask, pointing file and record of each scene).

**`layered_v2_128x128x64`**: one 128 px cell of each scene's 4 x 4 grid, all 64 frames, a
byte-for-byte crop of the scene with the scene's label. The cell is drawn: for an absent
scene any of the 16; for a present ground-stabilized scene any cell holding a ground-truth voxel;
for a present target-following scene the followed target's cell with probability 0.5, otherwise
another occupied cell. Each chip has the four files of a scene, its record giving the cell,
its origin, the mode, and whether it holds the followed target.

**The residual sets** hold `data_a1/`, `data_a3/` and `front_end/` per stem, as
`docs/front_end.md` describes: `float16` in read-noise sigma, in the sensor's frame, 0 where
the method variant has none, with a record holding the shifts and the packed valid masks. They do not
copy the volumes, masks, records or pointing files; those are the source set's, by stem.
Indices 0 to 599 were the front end's validation scenes.

## The split by index

The layered sets, the chip set and both residual sets share indices, and the split is by
index alone:

| Indices | Part | What it may be used for |
|---|---|---|
| 0 to 599 | validation set (the record's "development") | Choices are made on it; later stages may tune on it; no stage reports it as a test set. |
| 600 to 2399 | test set of a non-learned stage, training set of a learned one (the record's "held out") | A non-learned stage is scored here once with its code frozen. A learned stage trains here and is not compared here. |
| 2400 to 2999 | test set (the record's "reserved") | Nothing is tuned or trained on it. A stage reports on it once, with its code or weights and threshold frozen. |

The front end's test-set numbers are over 600 to 2999, scored once before the split was made
three ways, with nothing tuned on them. The test chips (indices 2400 to 2999) have been read once for the
shipped Stage 3 model, and the test set has been used for it. Where each range is held in the configs, and
what is and is not checked, is in `docs/external_scenes.md` section 6.7.

## The training chip sets, T4 and T10

`layered_v2_128x128x64` gives a learned stage 1800 training chips (indices 600 to 2399), of
which 1350 are target-present; the Stage 3 pages call that training set T1. Two larger sets cut more cells from
more scenes:

- **Block A**: scenes 600 to 2399 of `layered_v2_512x512x64`. Every occupied cell of a
  present scene, plus one empty cell of it drawn uniformly if it has one; one cell drawn
  uniformly from an absent scene. 11625 chips, 9825 with ground truth and 1800 without.
- **Block B**: 3000 new scenes, indices 3000 to 5999, from
  `configs/data/layered_512_v2_ext.yaml`, which is `layered_512_v2.yaml` with `n_scenes`
  6000 and a scratch dataset name, every other value and the seed unchanged, so its scenes
  are new scenes of the same set. Made in 12 index ranges of 250 scenes (B01 to B12): generate,
  write A1 and A3 with the frozen front end, cut the same cells as block A, check, promote,
  delete the range's 512 x 512 files. 19376 chips. No 512 x 512 file of block B is kept;
  a scene regenerates from its index.

A chip's stem is `vid{j}_{label}`, with `j` counted from 0 without a gap over block A's
scenes in index order and then block B's, each scene's cells in row-major order, and the
label the chip's own (1 exactly when its mask holds a ground-truth voxel). So **T4 is chips
`[0, 11625)`** (block A) and **T10 is all 31001**. `chip_index.csv` in each set gives, for
every `j`, the scene, cell, origin, label, mode, layer count, ground-truth voxels and whether the
chip holds the followed target. Over the whole set: 26201 chips with ground truth, 3600 empty cells
of present scenes and 1200 cells of absent scenes; 20508 ground-stabilized and 10493
target-following; 1237 of the 8879 target-following chips with ground truth hold the followed target (0.1393), against
about half in `layered_v2_128x128x64`. The class balance, non-ground-truth voxels over ground-truth voxels
of every mask, is 683.75 in block A and 688.938 over T10. All of this is in
`docs/results_data/data/handoff_0022_ws4-p4-3_training-chip-sets/blocks/close/layered_v2_train_128x128x64/dataset_metadata.json`
(T10's balance summed from its index ranges). Chips of one scene share its terrain, cloud, jitter
and hot pixels, so T10's 31001 chips are less variety than 31001 scenes.

## Regenerating the layered sets

Set the data root, then run each step from the repository root. Paths for runs and data as
in `docs/environment.md`.

```bash
export LSL_DATA_ROOT=/path/to/datasets

# scenes: all 3000, or any range (a scene depends on its index only); --resume skips finished scenes
python scripts/data/generate_layered.py --config configs/data/layered_512_v2.yaml \
    --start 0 --stop 3000 --workers 8 --run-dir <run>/gen --resume

# the one-chip set
python scripts/data/cut_layered_chips.py --config configs/data/layered_128_v2.yaml \
    --source-dir $LSL_DATA_ROOT/layered_v2_512x512x64 --out-dir $LSL_DATA_ROOT/layered_v2_128x128x64 \
    --workers 8 --run-dir <run>/chips --resume

# the residual sets: scenes (docs/front_end.md), then their chips
python scripts/data/write_front_end_residuals.py --data-dir $LSL_DATA_ROOT/layered_v2_512x512x64 \
    --indices 0-2999 --residual-out $LSL_DATA_ROOT/layered_v2_residual_512x512x64 \
    --residual-commit $(git rev-parse HEAD) --frozen-commit 9716821 --workers 8 --log <run>/front_end.jsonl
python scripts/data/cut_residual_chips.py --scenes $LSL_DATA_ROOT/layered_v2_residual_512x512x64 \
    --chips $LSL_DATA_ROOT/layered_v2_128x128x64 --out $LSL_DATA_ROOT/layered_v2_residual_128x128x64 \
    --indices 0-2999 --commit $(git rev-parse HEAD) --workers 8 --log <run>/chips_residual.jsonl

# the dataset record and the hash list
python scripts/data/build_metadata.py --layered --config configs/data/layered_512_v2.yaml \
    --data_root $LSL_DATA_ROOT/layered_v2_512x512x64 --dataset_name layered_v2_512x512x64 \
    --config_commit $(git rev-parse --short HEAD) --generator_commit $(git rev-parse --short HEAD)
```

The training chips are cut one index range at a time with `scripts/data/cut_training_chips.py`
(`cut`, `check`, `block-files`, `promote-record`, `done`, then `close`); its module docstring
gives the commands. Block B's scenes are made with
`generate_layered.py --config configs/data/layered_512_v2_ext.yaml --start 3000 --stop 3250`
and so on, and their residuals with `write_front_end_residuals.py` before the cut.

**Cost.** Generating the 3000 scenes took 6649 s at 8 workers on the development
workstation (the set's record, in the originating project). Writing A1 and A3 takes about 24
to 29 s a scene on one core (`docs/front_end.md`, Cost). The scene set takes about 151 GB and
its residuals about 201 GB.

**Thread counts.** Every script that generates scenes or runs the front end sets
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 (unless already set)
before NumPy is imported, so each worker uses one core. For the front end this also fixes
the order in which the predictor's least-squares fit sums: an `import numpy` placed above
those lines once changed the last bits of an A3 residual. Keep them first in any script you
add.

## Checking a regenerated set

**Volumes, masks and pointing files by sha256; records numerically.** A scene's volume, mask
and pointing file regenerate byte for byte. Its record does not always: the members computed
from a scene's cloud layers (`cloud_tau_scale`, `cloud_threshold`, `target_transmittance`, and
through them on some scenes `target_peak_sigma` and `realized_terrain_std_rendered_sigma`)
can differ in the last bits of their `float64` values between builds of Python and NumPy.
Compare records member by member to a relative tolerance of 1e-12, not by hash. The hash
list stays the check of a copy against the copy it was made from.

Against the shipped list, from inside the regenerated set's folder:

```bash
L=<package>/docs/results_data/data/handoff_0010_ws4-p4-2_tracked-full-sets/SHA256SUMS_layered_v2_512x512x64
# every volume, mask and pointing file present here (records left out)
ls data_all/*.npy label_msk/*.npy pointing/*.npy > <run>/mine.txt
awk 'NR==FNR {want[$1]; next} ($2 in want)' <run>/mine.txt $L > <run>/expected.txt
wc -l < <run>/mine.txt; wc -l < <run>/expected.txt   # equal: every file here is in the list
sha256sum -c --quiet <run>/expected.txt && echo ok
# or the first scenes only, e.g. 0 to 7
grep -E ' (data_all|label_msk|pointing)/vid[0-7]_[01](_mask)?\.npy$' $L | sha256sum -c
```

And a record against the original, member by member:

```python
import numpy as np
a = np.load("mine/scene_meta/vid0_1.npz", allow_pickle=False)
b = np.load("original/scene_meta/vid0_1.npz", allow_pickle=False)
assert sorted(a.files) == sorted(b.files)
for k in a.files:
    x, y = a[k], b[k]
    if x.dtype.kind == "f":
        assert x.shape == y.shape and np.allclose(x, y, rtol=1e-12, atol=0, equal_nan=True), k
    else:
        assert np.array_equal(x, y), k
```

**Residuals.** An A1 residual regenerates byte for byte; an A3 residual is compared
numerically, since the predictor's fit sums in an order the BLAS library sets. The residual
sets' hash lists are in the originating project and not in the package.

## What was found when sets were regenerated

- **On the machine that made them.** Scenes 0, 50, ..., 2950 of `layered_v2_512x512x64`,
  each generated a second time in its own process, were equal in all four files, 60 of 60.
  Six scenes (0, 600, 1200, 1800, 2400, 2999) generated under the 6000-scene config equalled
  the hash list. In every index range of new training scenes, the scenes whose index is a multiple
  of 50 were generated twice and equal. (The records of these checks are in the originating
  project.)
- **On a second machine**, whose CPU architecture the record does not state, with another
  build of Python and NumPy: scenes 0, 8, 12 and 1483 were regenerated; their volumes,
  masks and pointing files were sha256-equal to the list. The A1
  residuals of scenes 0, 8 and 12 were sha256-equal to the residual set's list and the A3
  residuals were not; scene 0's A3 residual RMS agreed to 13 digits over the same voxels. On
  the first layered set, since retired, records compared between that build and the
  generating one differed in the cloud-derived members by at most 1.5e-14 relative; the two
  cloud-free records compared were equal member for member. These are review checks recorded
  in the originating project; their files are not in the package.
- **From this package, at its validation.** Scenes 0 to 7 were regenerated with the commands
  above from the package as restored from the transfer files, in two places. On the x86-64
  workstation that generated the set, in a new Tier 0 venv (Python 3.11.18, NumPy 2.4.6): the
  24 volumes, masks and pointing files were sha256-equal to the shipped list, and all 8 records
  equal to the originals member by member, bit for bit. On an aarch64 GB10 node, on its CPU,
  in that node's Tier 1 env (Python 3.11.18, NumPy 2.4.6): the 24 files sha256-equal to the
  list; the 8 records equal to the originals to a relative 1e-12, with 2 to 5 members of each
  (`cloud_tau_scale`, `cloud_threshold`, and on some scenes `target_transmittance`,
  `target_peak_sigma`, `realized_terrain_std_rendered_sigma`) differing in their last bits, at
  most 1.42e-14 relative. Files:
  `docs/results_data/data/handoff_0048_ws7-p7-3b_build-and-validation/` (`sha256_x86_64.txt`,
  `sha256_aarch64.txt`, `records_x86_64.json`, `records_aarch64.json`; the validations of the
  two previous builds of this release gave the same four files byte for byte, under
  `docs/results_data/data/handoff_0043_ws7-p7-3a_rebuild-and-validation/` and
  `handoff_0038_ws7-p7-3_build-and-validation/`). Equality on the
  generating workstation shows the package regenerates the set; it does not show that another
  x86-64 machine does.
- **The swarm sets** were regenerated across CPU architectures (below).

**Not tried.** No layered scene has been generated on an x86-64 host of another make or
under RHEL. The front end has not been run on the aarch64 node's regenerated scenes or on
any of those hosts. Expect volumes and masks to match, records to match to the tolerance
above, and A3 residuals to differ in their last bits; for records on aarch64 that held on
the 8 scenes above, and the rest is untested.

## The swarm generator

Each scene is a `(T, H, W)` = `(64, H, W)` uint8 video. A dense background
swarm of `n_circles` identical small squares (`shape: square`,
`square_edge: 2`, so 2 x 2 px) moves with one shared velocity drawn per
scene from `speeds` (pixels per frame) and a random direction. Targets are
the same 2 x 2 squares moving with a different velocity: a different
direction, or with `samedir: true` possibly the same direction at a forced
different speed. The ground-truth mask marks target pixels in every frame (255 on,
0 off). Movers are clipped at the frame border (no wraparound).

Target placement (`target_sampler: grf_cluster`, the multi-target sets):

1. Scene `idx` is target-absent iff `idx % 4 == 3` (`grf_absent_modulo: 4`),
   so 25% of scenes are target-absent.
2. The scene is cut into sampler cells of `chip_size` px (the config calls them chips;
   they are not the chips of the layered sets). A per-scene fraction
   `u ~ Beta(2, 5)`, rescaled to `[1/10, 2/3]`, sets how many sampler cells `k`
   hold targets. A Gaussian random field is drawn over the grid of sampler cells
   (squared-exponential kernel, correlation length `grf_corr_length` in
   sampler cells) and the `k` cells with the highest field values are occupied, so
   occupied cells cluster.
3. Each occupied sampler cell's target count maps its field value linearly onto
   `grf_count_range`, plus Gaussian noise (`grf_count_noise_sigma: 1.0`),
   rounded and clipped; positions are uniform inside the cell.

The older `single` sampler (one target on even indices, none on odd) is what
`swarm_128x128x64` used; it is still the code default. That set also differs
in the swarm: `shape: disk` with `radius: 2`, 10,000 members, speeds 0.5 /
1.0 / 2.0 px/frame.

Full design rationale: `docs/specs/multi_target_swarm_128_dataset_spec.md`
and `docs/specs/multi_target_swarm_1024_v2_dataset_spec.md` (scrubbed copies;
this page is authoritative where they differ). The 512x512 v2 set has no spec of
its own; its config was derived from the 1024x1024 v2 design during the 512x512
Stage 1 diagnostics and recorded at commit `60cc2bd`.

### Seeds: how determinism works (read before regenerating)

The swarm generator splits the index range into batches of `batch_size` scenes and
seeds each batch with `numpy.random.default_rng(start_idx_of_batch)`. So the
scenes depend on `batch_size`. **Regenerate with the config's `batch_size`**
(50 for 512x512 and 1024x1024, 250 for 128x128) or you get different, equally valid,
scenes. `num_workers` only sets parallelism and does not change output;
`--start_idx` / `--total_scenes` select a slice and must start on a batch
boundary to reproduce the canonical bytes. (The layered generator seeds each
scene from its index instead, above.)

`swarm_128x128x64` is the exception to "one run from index 0": it was
generated as six separate invocations, each cut into 250-scene batches from
its own `--start_idx` (so batch seeds such as 3334 and 6584 occur, and each
invocation ends in a short batch). Reproducing it needs those six
invocations (below); one run from 0 gives different, equally valid, scenes
at indices 3334-9999 and 16667-29999.

### The swarm sets

| Dataset (directory name) | Config | Scenes (present / absent) | Per-scene files | Total on disk | Original generation wall |
|---|---|---|---|---|---|
| `multi_target_swarm_128x128x64` | `configs/data/multi_target_swarm_128.yaml` | 3000 (2250 / 750) | 2 x 1,048,704 B | about 6 GiB (plus GIFs if enabled) | 504 s, 12 workers |
| `multi_target_swarm_512x512x64` (v2) | `configs/data/multi_target_swarm_512_v2.yaml` | 3000 (2250 / 750) | 2 x 16,777,344 B | about 94 GiB | about 6,865 s (inferred), 8 workers |
| `multi_target_swarm_1024x1024x64` (v2) | `configs/data/multi_target_swarm_1024_v2.yaml` | 3000 (2250 / 750) | 2 x 67,108,992 B | about 376 GiB | about 16,000 s per 1000-scene slice, 3 machines in parallel |
| `swarm_128x128x64` (classifier, segmenter) | `configs/data/swarm_128.yaml` | 30000 (15000 / 15000) | 2 x 1,048,704 B | about 59 GiB | 9,331 s (two phases, three machines x 20 workers) |

| Dataset | Key parameters | Measured realized content (300-scene sample) |
|---|---|---|
| 128x128 | speeds 0.0625 / 0.125 / 0.25 px/frame, 30,000 swarm members, 32 px chips, 1-3 targets per chip | 2-17 frame-0 target components per scene, mean 7.7 |
| 512x512 v2 | speeds 0.25 / 0.5 / 1.0, 480,000 swarm members, 128 px chips, 1-10 targets per chip | 8-51 frame-0 components, mean 20.3; 2-9 occupied 128 px chips, mean 4.0 |
| 1024x1024 v2 | speeds 0.5 / 1.0 / 2.0, 1,920,000 swarm members, 128 px chips, 1-10 targets per chip, correlation length 1.5 chips | 28-155 frame-0 components, mean 77.4; 7-37 occupied chips, mean 17.3 |

Frame-0 component counts are a lower bound on the target count (adjacent
targets merge). On the 512x512 val split the system evaluation counts 4,143
3D target groups over 218 present scenes (6-45 per scene, mean 19.0).

<!-- Sources: scene model and sampler: src/localizer/synth/swarm.py
(_sample_grf_cluster_targets, _generate_video_grf_cluster); border clipping:
analysis/stage1_v0_10_percell/border_attribution.json meta.note_generator.
Per-file sizes: header + shape (64*H*W uint8 + 128 B .npy
header), confirmed by stat on the canonical copies; totals: originating repo
documents/notes/recon_2026_11_05_stage1_export_report.md section 4.1 (du -sh:
128x128 6.0G, 512x512 94G, 1024x1024 376G); 30k total: 2 x 1,048,704 B x 30000.
Present/absent, generation walls, realized counts: each dataset's
dataset_metadata.json (128x128: wall_seconds_total 504, realized_n_summary mean
7.713 min 2 max 17; 512x512: wall_seconds_total 6865 "inferred from scene
mtimes", realized_n_summary mean 20.257 min 8 max 51, realized_k_summary mean
4.043 min 2 max 9; 1024x1024: per-node wall 15911-16052 s,
per_scene_realized_target_counts mean 77.43 min 28 max 155,
per_scene_realized_k mean 17.28 min 7 max 37). 30k labels: classifier
manifest dataset field. 4,143 groups: originating run artifact
analysis/stage1_v0_10_percell/per_target_recall.json results.A
(total_targets 4143, per_scene_target_count min 6 max 45 mean 19.005). -->

## Regenerating the swarm sets

Set the data root once, then run the config as shipped. Output goes to
`$LSL_DATA_ROOT/<dataset>/{data_all,label_msk}/`.

```bash
export LSL_DATA_ROOT=/path/to/datasets
lsl-generate --config configs/data/multi_target_swarm_128.yaml        # about 6 GiB
lsl-generate --config configs/data/multi_target_swarm_512_v2.yaml     # about 94 GiB
lsl-generate --config configs/data/multi_target_swarm_1024_v2.yaml    # about 376 GiB

# swarm_128x128x64 (about 59 GiB): six invocations, as originally generated
for s in "0 3334" "3334 3333" "6667 3333" "10000 6667" "16667 6667" "23334 6666"; do
  set -- $s
  lsl-generate --config configs/data/swarm_128.yaml --start_idx $1 --total_scenes $2
done
```

The 30k set is slow on one machine: about 10.6 s per scene per worker
process (measured with one worker on an x86-64 laptop CPU), so about 88
CPU-hours in total; `num_workers` in the config is 20.

Split a long generation across machines by batch-aligned slices (each
machine writes its own index range into the same layout; merge the
directories afterwards):

```bash
lsl-generate --config configs/data/multi_target_swarm_1024_v2.yaml --start_idx 0    --total_scenes 1000
lsl-generate --config configs/data/multi_target_swarm_1024_v2.yaml --start_idx 1000 --total_scenes 1000
lsl-generate --config configs/data/multi_target_swarm_1024_v2.yaml --start_idx 2000 --total_scenes 1000
```

Then write the metadata record beside the data (realized-content statistics,
spot hashes):

```bash
python scripts/data/build_metadata.py --config configs/data/multi_target_swarm_512_v2.yaml \
    --data_root $LSL_DATA_ROOT/multi_target_swarm_512x512x64 \
    --dataset_name multi_target_swarm_512x512x64 --dataset_version v2 \
    --config_commit <commit> --generator_commit <commit>
```

## Checking the swarm sets

sha256 of the first file of each set as originally generated (full hash where
recorded, otherwise the first 16 hex characters):

| Dataset | File | sha256 |
|---|---|---|
| 512x512 v2 | `data_all/vid0_1.npy` | `df49f98a56ff4b73056fa1d8f8f187cc245531c70d749c254d4f1d77853a04c5` |
| 512x512 v2 | `data_all/vid1500_1.npy` | `409d84c706084fc8483654219d5fdc42e19bacc7b3cda42270f587b5d159cd31` |
| 512x512 v2 | `data_all/vid2999_0.npy` | `f6bf39618d3907d73c358c32e5b4d93d04a388dc9c320f837cd5d1532c3583b3` |
| 512x512 v2 | `label_msk/vid0_1_mask.npy` | `d0ac7f143c8abc49158aeb5623722423e70bb8bcb938cda788adbec56cd01250` |
| 128x128 | `data_all/vid5_1.npy` | `13a2798fb088dc0a...` |
| `swarm_128x128x64` | `data_all/vid0_1.npy` | `6441d21127f253429383d1464ad5a2fed095a738d554eb846517c09053034c43` |
| `swarm_128x128x64` | `data_all/vid3334_1.npy` | `d1e39e57e073fd083ef76ad636d935cc0c3eb938304f41cf97dd4a14ca7e160a` |
| 1024x1024 v2 | `data_all/vid5_1.npy` | `bc66936d3aaab943...` |

```bash
sha256sum $LSL_DATA_ROOT/multi_target_swarm_512x512x64/data_all/vid0_1.npy
```

**Bit-exactness, measured.** Batch 0 of the 512x512 v2 set (indices 0-49, seed
0) was regenerated on Linux x86-64 with numpy 2.4.6 and compared byte for
byte against the original, which was generated on aarch64: all 100 files
(50 videos, 50 masks) identical. This is a measured result for that platform
pair and numpy version, not a guarantee for other numpy versions; if your
hashes differ, compare distribution statistics (`build_metadata.py` output)
before assuming a bug.

The same holds for `swarm_128x128x64`: its first batch (indices 0-249, seed
0), regenerated on x86-64 with numpy 2.4.6 by the current generator with
`configs/data/swarm_128.yaml`, matched the original aarch64 bytes in all 500
files, as did two-scene diagnostic runs at the start of each of the other five
invocations (3334, 6667, 16667, 23334) and at the short last batch (29834).

<!-- Sources: 512x512 hashes: $LSL_DATA_ROOT/multi_target_swarm_512x512x64/
dataset_metadata.json spot_hashes_sha256; 128x128 and 1024x1024 prefixes: recon
report sections 4.4 and 4.5 ("vid5_1.npy is 13a2798fb088dc0a",
"vid5_1.npy is bc66936d3aaab943"); bit-exactness: originating repo
documents/notes/validation_2026_11_05_export.md section 6 ("identical=100
differ=0 missing=0", numpy 2.4.6); swarm_128x128x64: its dataset_metadata.json
(spot_hashes_sha256, per_partition_layout, wall_seconds_total 9331) and the
originating repo's validation record documents/notes/validation_2026_11_05_export.md section 9c
("identical=500 differ=0 missing=0", real 44m8s for 250 scenes, one worker). -->

### The classifier and first segmenter training set (`swarm_128x128x64`)

30,000 whole 128x128 scenes from the `single` sampler (one anomalous mover on
target scenes), 15,000 / 15,000; config `configs/data/swarm_128.yaml`,
regenerated bit-identically as described above. Its generator config had been
retired in the originating repository and was recovered from that
repository's history; the generation parameters are verbatim.

A second copy generated in the originating environment from the same config
and indices differs from the canonical one at about two thirds of the indices.
That copy was generated as one run from index 0, so its batch starts (and
seeds) differ from the canonical six-invocation layout exactly where the two
grids diverge (indices 3334-9999 and 16667-29999); it is a different, equally
valid draw. Scoring the classifier on it moves the confusion counts by a few
samples (`docs/classifier.md`). Check `vid3334_1.npy` against the hash table
before relying on a copy.

A deployment-style training set (128x128 crops of 512x512 scenes) is the
recommended next training set for the classifier; see `docs/limitations.md`.

## Smoke sets

For checking that code runs, not for measuring anything (a smoke test: the real command on
a tiny input):

```bash
# 40 scenes at 128x128, about 1 minute: used for the 1-epoch smoke-test training of the swarm models
lsl-generate --config configs/data/multi_target_swarm_128.yaml --output_root $LSL_DATA_ROOT/smoke_128 \
    --total_scenes 40 --batch_size 20 --num_workers 2 --save_gifs false

# 10 scenes at 512x512: enough to run the pipeline evaluation end to end
lsl-generate --config configs/data/multi_target_swarm_512_v2.yaml --output_root $LSL_DATA_ROOT/smoke_512 \
    --total_scenes 10 --batch_size 2 --num_workers 5

# the first 8 layered scenes, then check them against the shipped list (above)
python scripts/data/generate_layered.py --config configs/data/layered_512_v2.yaml \
    --name layered_v2_512x512x64 --start 0 --stop 8 --workers 8 --run-dir <run>/gen_smoke
```

The 16-scene stand-in sets that run the path from a scene set to Stage 3 end to end are in
`docs/external_scenes.md` section 11. The test suite builds its own tiny fixtures
(`tests/data/` and `tmp_path`) and needs no generated data.

## Known to be wrong or missing

- **All data is synthetic.** The layered sets model terrain, cloud, residual motion, a
  target-following line of sight, hot pixels and cosmic-ray hits from a description of the real sensor, not from
  real imagery. Nothing in the package has been measured on a real background.
- **Target speed.** Every layered set's targets move at a mean of 0.25 to 1.5 px/frame,
  never over 2.0 px/frame. Faster targets are outside every set's range, and a target-following line
  of sight that travels most of the frame's side over a scene is in none of them.
- **Scene size and frame count are fixed** at 512 x 512 x 64 in every layered set; other
  sizes exist only in the stand-ins.
- **Regeneration across machines** is measured for the swarm sets on one numpy version and two
  CPU architectures, and for the layered sets on two builds of Python and NumPy only (above).
- **Records are not byte-reproducible across builds**, and A3 residuals are not either; both
  are compared numerically.
- **The training chips are not independent scenes**: about 6.5 chips a scene in block A share
  each scene's background.
- **The 512x512 swarm v2 generation commit and wall time** are inferred from file timestamps;
  no generation log was kept.
