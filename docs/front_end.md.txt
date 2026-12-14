# The front end: non-learned background removal

Words this page uses in a project sense (stage, front end, residual, chip, cell, target,
target-frame, target-present and target-absent, target-following scene and followed
target, cosmic-ray hit) are defined where first used and collected in
[the glossary](glossary.md). A stage is one model or non-learned step of the detection
cascade. A target on this page is a target of the scene record, counted at its recorded
position in each frame.

The front end, the non-learned preprocessing that suppresses background before Stage 3
and track-before-detect, turns a scene, a `(T, H, W)` volume of counts and its pointing path, into
residuals: the frames less a prediction of everything that does not move with a target.
Nothing in it is trained. Two of its method variants, A1 and A3, are written to disk as residual
sets, and those residuals are two of the inputs of Stage 3 (`docs/segmenter.md`) and the
input of track-before-detect (`docs/track_integration.md`). The code is in
`localizer.gate` (`sensor_artifacts`, `terrain_alignment`, `scene_predictor`,
`registered_median`, `front_end_arms`, `pointed_front_end`, `residual_dataset`) and its
constants in `configs/gate/`.

Numbers on this page are read from files under `docs/results_data/front_end/`, copied
unchanged from the originating project's record; a number whose file could not ship says
so. Short names used below:

- `FE-dev`: `docs/results_data/front_end/handoff_0011_ws3-p3-3_front-end-on-tracked-scenes/tables.md`
  (validation scenes 0 to 599 of `layered_v2_512x512x64`, the record's "development" scenes;
  every method variant and both ways).
- `FE-held`: `docs/results_data/front_end/handoff_0012_ws3-p3-4_residual-sets/tables.md`
  (test scenes 600 to 2999, the record's "held-out" scenes, with the validation-set numbers
  beside them).
- `FE-walk`: `docs/results_data/front_end/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/`
  (two stand-in sets run end to end through the path to Stage 3).

## What it is

Four components, applied in this order to each scene.

**1. Artifact correction, by sharpness** (`sensor_artifacts.clean`,
`configs/gate/sensor_artifacts.yaml`). A hot pixel (one sensor pixel bright in every
frame) and a cosmic-ray hit (one pixel bright in one frame) are added after the optics and are one
pixel wide. Light that came through the optics never is: for a Gaussian PSF of FWHM 2.0 px
integrated over the pixel, a point of light leaves on its four edge neighbours a mean of
at least 0.5391 of what it leaves on its brightest pixel, wherever it sits inside the
pixel. A pixel is classified as an artifact when it stands at least 5 sigma over the median of a ring of
radius 2 to 3 px around it and its edge neighbours fall clearly below that ratio (a shape
statistic below -5 of its own sigma, against a ratio threshold of half the PSF's
minimum). A pixel classified as an artifact in at least half the frames is a hot pixel; the rest are cosmic-ray hits.
Each pixel classified as an artifact is replaced by the mean of its neighbours not so classified in that frame.
Artifact correction runs on the unregistered frames, before any shift, because a hot pixel is
fixed on the sensor and resampling would spread it.

**2. Terrain alignment, translation only** (`terrain_alignment.estimate_terrain_shifts`,
`configs/gate/terrain_alignment.yaml`). One sub-pixel shift `(d_row, d_col)` per frame
against the reference frame `T // 2`, measured from the pixels. Many small tiles are
measured apart, so a frame's tile estimates fall into clusters, one for each rigid layer
that covers enough of the frame: the terrain and each cloud layer. A seed stage measures
64 px tiles against the zero-shift median over time by phase correlation, whose peak is
read within half a tile, +/-32 px; three refinement passes measure 32 px tiles against the
median of the registered frames by one Lucas-Kanade step each. Which cluster is the terrain
is decided by one rule: **the frames arrive with the sensor's own motion already removed,
so of the consistent motions a scene holds, the terrain's is the one with the least
travel over the scene.** One candidate per frame is chosen so that the chosen track's
summed squared step from frame to frame is least. No number for how far anything moves is
used. Rotation about the line of sight and a change of scale are not modelled.

**3. The scene predictor** (`scene_predictor`, `configs/gate/scene_predictor.yaml`). Each
voxel is predicted as a weighted sum of a 7 x 7 window in four other frames of the same
scene, at offsets `-b, -a, +a, +b`. The 196 weights are fitted by least squares on that
scene alone, on a seeded sample of 250000 voxels with the scene's mean removed. The
residual is the frame less the prediction. Frames without all four neighbours have none.

**4. The median over time** (`registered_median`, `configs/gate/registered_median.yaml`):
the registered frames' median, sampled back at each frame's shift, where at least 16 frames
saw the ground.

**The method variants** (`configs/gate/front_end_arms.yaml`):

| Variant | Frames it works on | Removal |
|---|---|---|
| A1 | artifact-corrected, then registered | median over time |
| A2 | uncorrected and unregistered | predictor on the frames 1 and 2 away |
| A3 | artifact-corrected, then registered | predictor on the frames 1 and 2 away |
| A4 | artifact-corrected, then registered | predictor on the frames 2 and 4 away |
| A5 | artifact-corrected, then registered | predictor on the frames 4 and 8 away |

A2 is in the table and was run on the first layered set only, where a predictor on frames
that are not registered failed; it has not been run on the current sets. A shorter gap holds
more of a moving cloud and keeps less of a slow target; a longer gap keeps more of the
target and lets the cloud through. A1 removes a still background and nothing that moves.

**The score** of a voxel, used by every measurement below, is the residual in read-noise
sigma through the filter matched to the PSF, scaled so that white noise of 1 sigma comes
out at 1 (`front_end_arms.matched_filter_score`).

**The pointing path in front** (`pointed_front_end`). A target-following scene (rate-tracked
pointing; the record's "tracked" or "followed" scene), whose line of sight follows a target
(the followed target), arrives with every scene content displaced by `-p(t)`, the
pointing path (`docs/external_scenes.md` section 4 gives the file and its sign). The
least-travel premise fails on such unregistered frames and holds again once the path is
undone. `measure_shifts` rounds the path's shift `-(p(t) - p(T // 2))` to whole pixels,
cuts every frame to the ground that all frames share after those whole-pixel shifts (pure
indexing, no resampling), and runs the alignment on the cut frames, which measures what
the path left: its fraction of a pixel, the residual drift and the jitter. The frames are
registered once by the sum, on a canvas that holds every frame, so no part of a frame is
dropped. Every method variant returns its residual in each frame's own coordinates, where the ground-truth
mask and the chips are: A1 by sampling the median back at each frame's shift, a predictor
variant by carrying its canvas residual back, which is a second resampling of the residual.
For a scene that follows nothing the path is zero, the cut is the whole frame, and the
shifts are the alignment's own.

**Ground every frame shares.** The cut leaves a window that every frame covers, and the
alignment needs one 64 px seed tile and one 32 px refinement tile of it along both axes.
Along an axis the window is the frame's side less the line of sight's travel along it. A
followed target moving at `v` px/frame at an angle `theta` from the nearer axis moves the
line of sight about `(T - 1) v cos(theta)` px along that axis over `T` frames, so on a
frame of side `S` the scene is refused when that exceeds `S - 64`. For headings drawn
uniformly, the share of target-following scenes refused is
`arccos((S - 64) / ((T - 1) v)) / (pi / 4)` once `(T - 1) v` exceeds `S - 64`: on
512 x 512 x 64 scenes, 0.61 at 8 px/frame, 0.84 at 9 and 0.99 at 10, and every target-following
scene from 10.1 px/frame up. A scene that follows nothing is never refused this way. On the
synthetic sets, whose followed targets move at most 2.0 px/frame, the front end refused no
scene: it wrote residuals for all 3000 scenes of `layered_v2_512x512x64` (the residual set's
record, in the originating project).

**What happens to a refused scene.** The front end raises (`common_ground` when the
frames share no ground, `tile_grid` when the window is narrower than a tile).
`scripts/data/write_front_end_residuals.py` tells that geometry from a fault, writes no
residual files for the scene and a log line with `"refused": true` and the reason, goes
on, and exits 1 at the end unless `--allow-refusals` is given. The chip cutters that read
residuals leave the scene out; the `raw` input configuration's chips, cut with `--no-residuals`, keep it.
`scripts/data/check_scene_set.py` names each such scene as `FAIL [pointing.reach ...]`
before the front end runs. `docs/external_scenes.md` sections 6.6, 10 and 11 say what this
does to a provided set and to the trainer's validation range.

**The residual sets** (`localizer.gate.residual_dataset`). Only A1 and A3 are written.
Under a set's folder, for each scene stem `vid{idx}_{label}`:

- `data_a1/<stem>.npy` and `data_a3/<stem>.npy`: `float16` `(T, H, W)`, the residual in
  read-noise sigma (counts divided by `read_noise_counts`, 16), in the sensor's frame, 0
  where the method variant has no residual.
- `front_end/<stem>.npz`: the record. The summed shifts `shifts_px`, the reference frame,
  the read noise and the units, per method variant its frame (`frame_a1`, `frame_a3`), the frames
  that hold a residual (`has_residual_<arm>`) and the valid mask packed into bits
  (`valid_<arm>`), each resampling's edge margin, the artifact correction's counts (replaced voxels,
  hot pixels, cosmic-ray hits), and the commits it was written from.

A zero in a residual file is not "no residual": the valid mask says where a residual is.
`residual_dataset.load_residual(root, arm, stem)` returns the residual, its unpacked mask,
and its frame. `residual_dataset.residual_chip` crops a scene's residual and mask at a
chip's cell. Masks, volumes, scene records and pointing files are not copied into a
residual set; they are the source set's, by stem.

**Why A1 and A3 are the ones written.** With no cloud A1 is the full-strength residual:
on the test set, its median scene has a recall of 0.997 over visible target-frames (a
target-frame is one target in one frame) at one false positive per frame, where A3's is 0.660
(ground-stabilized) and 0.669 (target-following), because a predictor
on the nearest frames takes part of a target into its prediction. Under cloud A1 fails
(median per-scene T_1, the operating threshold at one false positive per frame defined
below, 251.2 sigma with one layer, ground-stabilized) and A3 is the variant that
holds the background (6.6). A5 adds nothing to A1 without cloud and holds no cloud (median
per-scene T_1 26.0 with one layer). A4 sits between: it holds cloud on about half of the
one-layer scenes (0.51 of them have a per-scene T_1 under 10 sigma, against 0.85 for A3) and few
two-layer ones (0.15 against 0.56), and keeps more of a slow target. All numbers in this
paragraph are on the test set, `FE-held`. Every method variant is deterministic, so A4 or A5 can be written
later with `--residual-arms A1 A3 A4`.

## What it was built on

Nothing is fitted to a dataset. Every constant in the four configs carries its reason as a
fact a sensor's owner knows (64 frames of 512 x 512, 16-bit counts, read noise 16 counts,
PSF FWHM 2.0 px with pixel integration) or a general argument; the methods read no
generator config and no scene record. What a method is given is the volume and the
pointing path, nothing else.

It was designed on synthetic scenes all the same. The artifact correction, the alignment, the
predictor and the method variants were built and tuned on validation scenes 0 to 599 of a
first layered set that had no target-following scenes and has since been retired. Four of the
alignment's choices were made from validation-set scores, each listed in the config with its
earlier value (for one: requiring 6 seed tiles to make a candidate motion registered 99 of
that set's first 120 validation scenes under 0.1 px, against 94 at 3,
`configs/gate/terrain_alignment.yaml`).
The first alignment kept whatever motion most of the frame agreed on and followed the cloud
on some cloudy scenes; the least-travel rule replaced that. The pointing path was
then put in front for the current set, `layered_v2_512x512x64`, where about a third of the
scenes follow a target, and checked on its validation scenes 0 to 599. The code was then
frozen, and scenes 600 to 2999 were scored once.

## What it has been measured to do, and on what

**How it is scored.** A candidate detection (the record's "mark") is a local maximum of the
score within 2 px; at or over the threshold it is a detection. A detection within 2.0 px of
a target's recorded position in its frame is a true positive; every other detection is a
false positive (the record's "off-target mark"). Candidate detections and target-frames
within 12 px of the frame's edge are not counted. A scene's per-scene T_1 (the record's
"own T_1") is the score at or above which that scene has one false positive per frame, and
its recall is the share of its counted visible target-frames detected at that score. A lower
per-scene T_1 means the background is held closer to the noise; A1 on scenes with no cloud, whose
residual is the noise (RMS 1.00 sigma over the voxels of all scenes of a subset taken together), reads 4.5. A visible target-frame where a
method variant has no residual is counted apart, never as a miss. The scorer reads the ground-truth mask and the scene record; the method
does not. The scenes are `layered_v2_512x512x64` (`docs/data.md`), split by index: 0 to 599
the validation set, 600 to 2999 the test set (the front end's test range covers what later
stages split into a training range and a test range, 2400 to 2999).

**Test set, by mode and cloud-layer count, pointing path in front** (`FE-held`; per scene
medians; R2 is a non-learned median registered by its own whole-frame shifts, as a baseline):

| Mode, cloud layers | Scenes | Alignment within 0.1 px / over 1 px | Best variant | Its median per-scene T_1, sigma | Its median recall at per-scene T_1 | Share of scenes with per-scene T_1 under 10 | R2: median per-scene T_1 |
|---|---|---|---|---|---|---|---|
| ground-stabilized, 0 | 299 | 299 / 0 | A1 | 4.5 | 0.997 | 0.99 | 20.7 |
| ground-stabilized, 1 | 684 | 572 / 17 | A3 | 6.6 | 0.341 | 0.85 | 173.4 |
| ground-stabilized, 2 | 644 | 426 / 45 | A3 | 8.9 | 0.107 | 0.56 | 261.2 |
| target-following, 0 | 171 | 171 / 0 | A1 | 4.5 | 0.997 | 1.00 | 36.3 |
| target-following, 1 | 316 | 281 / 13 | A3 | 6.0 | 0.375 | 0.91 | 177.2 |
| target-following, 2 | 286 | 213 / 25 | A3 | 8.8 | 0.080 | 0.57 | 253.5 |

With no cloud the problem is solved by A1 in both modes. With one layer A3 leaves a
residual near the noise on most scenes, and a third of the visible target-frames clear the
threshold of one false positive per frame one frame at a time. With two layers about half the scenes come out near
the noise and the median scene detects about a tenth of its target-frames. A target-following scene, given
its path,
reads as a ground-stabilized scene of the same cloud-layer count. These are per-scene
thresholds; at one threshold for a whole subset, a few scenes set it for all: A3's
subset-level T_1 with one layer, ground-stabilized, is 23.2 sigma and its recall there 0.017
(`FE-held`). Track-before-detect exists for that (`docs/track_integration.md`).

**The validation scenes read the same** (`FE-held`, last column): A1's median per-scene T_1
with no cloud 4.5 and recall 0.997; A3's with one layer 6.4 (ground-stabilized) and 6.0
(target-following), recall 0.326 and 0.395; with two layers 10.5 and 8.0, recall 0.069 and 0.116.

**Without the pointing path.** On the 202 target-following validation scenes, the same code with a
zero path (the "measured" alignment mode) registered 126 scenes worse than 1 px against the recorded
terrain displacement, against 4 with the path (`FE-dev`, alignment table: target-following over 1 px
18 of 44 with no cloud, 40 of 73 with one layer, 68 of 85 with two, against 0, 1 and 3).
It failed on 36 of the 41 cloudy scenes where a cloud layer travels less in the frame than
the terrain, which is the least-travel rule taking the cloud, and also on 72 of the 117
other cloudy scenes. With no cloud it failed by the line of sight's extent: on none of the
22 scenes whose line of sight travelled under 40 px and on 18 of the 22 that travelled 40 px
or more (this split is from a file of the originating project that could not ship,
`close_checks.json`). A target-following scene's A1 without the path had a median per-scene T_1 of 4.5
with no cloud but a 75th percentile of 89.4, and A3's median recall with two layers fell
from 0.116 to 0.000 (`FE-dev`). The pointing path alone, with no alignment after it (R2p),
leaves the jitter in: median per-scene T_1 37.1 with no cloud (`FE-dev`).

**The alignment's cost where it errs.** On validation scenes 0 to 119, A3 run with the
recorded terrain displacement in place of the measured shifts had a median per-scene T_1 of
5.5
against 6.7 with one layer, ground-stabilized, and 8.0 against 12.1 with two (`FE-dev`,
"the exact runs"). The alignment from pointing data is over 1 px on 62 of the 1627 test-set
ground-stabilized scenes and 38 of the 773 target-following ones, all with cloud (`FE-held`,
alignment table); there both residuals leave terrain in.

**A3's signal retention.** On validation scenes 0 to 119, the median of A3's score
over the score of the target's own rendered signal alone is 0.259 to 0.383 by subset, against 0.960 to
0.983 for A1 and 0.578 to 0.724 for A4; for targets slower than 0.5 px/frame over the
ground A3's signal retention is 0.107 to 0.128 (`FE-held`, "Kept"). A slow target is partly predicted from
the frames beside it.

**The followed target** is detected as the others are. Over the target-present,
target-following test scenes together, A3's micro-averaged recall is 0.625 over the followed
target's counted target-frames against 0.618 over the others' with no cloud, 0.385 against 0.369 with one layer, 0.140 against 0.144 with two;
A1 with no cloud 0.993 against 0.994 (`FE-held`, "The followed target apart").

**Where a method variant has no residual.** On the test set, visible target-frames with no
score: A1 0.007 (ground-stabilized) and 0.008 (target-following), A3 0.094 and 0.099, A5 0.275 and 0.295 (`FE-held`).
A3 has none in its first and last two frames and in a band at the frame's edge left by the
carry back to the sensor's frame.

**The artifact correction**, validation scenes against the record (`FE-dev`): of 9627 recorded hot
pixels on ground-stabilized scenes 9524 found and 103 missed, with 9541 classified as hot pixels; of 19028
cosmic-ray hits 18396 found. On target-following scenes 5182 of 5184 hot pixels and 8881 of
9186 cosmic-ray hits. Visible
target-frames with a replaced pixel within 1 px: 0.0004 and 0.0006.

**Cost**, validation scenes, one core per scene at 8 workers, medians (`FE-dev`): the whole
run with alignment from pointing data 28.87 s a scene ground-stabilized and 24.19 s target-following, of which the alignment
8.50 and 6.83 s, the artifact correction 0.83 and 0.84 s, A1 1.94 and 1.98 s, A3 2.68 and 3.32 s. The
scorer's whole scene, every method variant and the non-learned baselines, 64.12 and 66.39 s.

**Refused scenes, on two stand-in sets** (`FE-walk`). Each is 16 synthetic 512 x 512
scenes made to differ from the training sets as a provided set may: targets on straight
paths, half of the scenes following one. With 96 frames and targets at 3 to 5 px/frame, the
checker failed 1 scene of 16 (`checker/512x512x96.txt`), the one target-following scene of 8 whose
line of sight travelled 465 px along the rows, leaving 47 x 510 px of shared ground
(`walk_512x512x96/front_end.jsonl`, scene 7; `make_512x512x96/stand_in_summary.json` holds the 8
target-following scenes). With 64 frames and targets at 8.0 to 10.0 px/frame
(`make_512x512x64_fast/stand_in_summary.json`), it failed 6 of 16 scenes
(`checker/512x512x64_fast.txt`), all of them target-following: 6 of the 8 target-following scenes, where the
arithmetic above expects about 0.83 of them for speeds drawn uniformly from 8 to 10. The residual writer refused the five of those
it was run on (scenes 0, 2, 7, 9 and 11; the sixth, scene 13, is in the stand-in set's test range
the end-to-end run does not write) and wrote the rest (`walk_512x512x64_fast/front_end.jsonl`).

## What is known to be wrong with it

- **Translation only, and a premise.** The alignment measures one shift per frame and keeps
  the motion with the least travel. A collection that rotates about the line of sight or
  changes scale over a scene is not represented, and a scene whose least-travel motion is
  not the terrain gets wrong shifts with no error raised. Whether real collections meet
  "the sensor's motion is already removed", or, for target-following scenes, "the pointing path
  removes it", is unknown. Nothing checks that what the path leaves is within the seed's
  +/-32 px reach.
- **It refuses target-following scenes whose frames share too little ground.** That is geometry,
  not a fault, and it gets worse with speed: at 8 px/frame on 64 frames of 512 x 512 about
  0.61 of target-following scenes, at 10 px/frame nearly all. A refused scene has no A1 or A3
  residual, so an input configuration that reads them loses it. A front end that registers frames over a
  moving window of them would not have this limit; none exists.
- **Under cloud it dims the targets.** A3 retains about a third of a target's rendered signal, and a
  tenth of a slow one's. With two layers about half the scenes are left well above the
  noise. The alignment is over 1 px on 62 of 1627 test-set ground-stabilized scenes and 38
  of 773 target-following ones (`FE-held`).
- **A3 is not white noise.** Its residual is resampled twice, so its noise is smoothed:
  RMS away from ground truth, over the voxels of all scenes of a subset taken together, 0.92 sigma ground-stabilized and 0.87 target-following with no cloud,
  against A1's 1.00 (`FE-held`). A predictor residual in one frame also holds the noise of
  the frames it was predicted from, so neighbouring frames are correlated
  (`docs/track_integration.md` gives the measured correlations).
- **An A3 residual is not reproducible to the bit across builds.** The predictor's
  least-squares fit sums in an order that depends on the BLAS library and its thread count.
  Every script of the front end sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` to 1 (unless the environment already sets them) before NumPy is
  imported. An `import numpy` placed above those lines once made one A3 file differ in its
  last bits from the set on record; moved below them, the output was equal again (the
  before-and-after hashes are in the originating project). Keep those lines first in any
  script that runs the front end. On another machine with another build of Python and NumPy,
  regenerated A1 residuals matched the set on record byte for byte and A3 residuals did not;
  compare an A3 residual numerically (`docs/data.md`).
- **It was chosen on synthetic scenes.** Its constants come from sensor facts, but its
  design and four of its choices were made on synthetic validation scenes with targets
  at a mean speed of 0.25 to 1.5 px/frame. No real background has been run through it.
- **A2, A4 and A5 have no residual sets.** They can be written from the same code.

## Run it

Check a scene set first, then write residuals. Data and runs roots as in
`docs/environment.md`.

```bash
# name every scene the front end will refuse, before it runs
python scripts/data/check_scene_set.py --data-dir $LSL_DATA_ROOT/<set> \
    --chip-config configs/data/layered_128_v2.yaml

# write A1 and A3 for a range of scenes; one log line a finished or refused scene; a rerun resumes
python scripts/data/write_front_end_residuals.py --data-dir $LSL_DATA_ROOT/<set> --indices 0-599 \
    --residual-out $LSL_DATA_ROOT/<set>_residual --residual-commit $(git rev-parse HEAD) \
    --frozen-commit 9716821 --workers 8 --log <run>/front_end.jsonl --allow-refusals

# score every method variant against ground truth (synthetic sets only: it reads the scene record)
python scripts/data/score_pointed_front_ends.py --data-dir $LSL_DATA_ROOT/layered_v2_512x512x64 \
    --indices 0-599 --split development --out-dir <run>/score_dev --workers 8
```

`--frozen-commit` is a label written into each record; `9716821` is the commit the front
end's code was frozen at in the originating project. Without `--allow-refusals` the writer
exits 1 when any scene was refused, after writing every other scene. The scorer's
`--pointing-only --residual-out <dir>` scores and writes in one pass, as the residual sets
on record were made. A scene takes about 24 to 29 s on one core for the front end alone
(Cost, above).
