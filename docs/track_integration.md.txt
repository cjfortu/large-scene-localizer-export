# Track integration (track-before-detect): summing a residual along the paths a target could take

Words this page uses in a project sense (stage, front end, residual, chip, target,
target-frame, target-present and target-absent, target-following scene, strict and track-aware) are
defined where first used and collected in [the glossary](glossary.md). A stage is one model
or non-learned step of the detection cascade. A target on this page is a target of the
scene record, counted at its recorded position in each frame.

A non-learned stage after the front end (the non-learned preprocessing that suppresses
background), of the kind called track-before-detect. It sums one front-end method
variant's matched-filter score along short paths
over the ground and reports, for each voxel, the best sum and the path that gave it.
Nothing in it is learned. It exists so that a learned stage has a number to beat that a
baseline with no fitted part already reaches on the same scenes. **Stage 3 does not use it**:
Stage 3 reads the raw chip and the A1 and A3 residual chips (`docs/segmenter.md`), not an
integrated score, and no integrated score has been written as a dataset.

Code: `localizer.gate.track_integration`, config `configs/gate/track_integration.yaml`,
scorer `scripts/data/score_track_integration.py`. Numbers on this page are read from files
under `docs/results_data/track_integration/`, copied unchanged from the originating
project's record. Short names used below:

- `TI-all`: `docs/results_data/track_integration/handoff_0015_ws5-p5-2_held-out-and-reserved/p5_2.md`
  (validation scenes and the test scenes 600 to 2399 and 2400 to 2999, by method variant,
  integrator, subset and matching rule).
- `TI-dev`: `docs/results_data/track_integration/handoff_0013_ws5-p5-1_track-integration/tables.md`
  (validation scenes only, with the measurements of the residual's noise; its rows for
  the per-scene input-selection rule are of an earlier rule, since replaced, and are not used here).

## What it is

**The input** is one method variant's residual from a residual set (`docs/front_end.md`): the
`float16` residual in read-noise sigma, its valid mask, and the scene's front-end record.
The stage passes the residual through the front end's matched filter, then standardizes
each frame by its own median and measured spread. It does not run the front end and does
not read the volume, the ground-truth mask or the scene record.

**The integrators:**

| Name | What it sums |
|---|---|
| N | Nothing: the input's own matched-filter score. The front end alone. |
| S5, S9, S17 | A straight segment over the ground at constant velocity, over the 5, 9 or 17 frames centred on the frame scored; the largest sum over a bank of velocities on a grid of step `1 / half-window` px/frame, up to 1.5 px/frame. |
| B | A path whose velocity changes by at most one grid step (0.5 px/frame on each axis) from one frame to the next, over 18 frames that hold the frame scored. |

**Paths follow the ground.** A residual is in the sensor's frame. The record's summed
shifts `d_t` (the pointing path plus what the alignment measured) say where ground appears
in each frame: a path at ground velocity `v` through sensor position `x` in frame `t0` is
at `x + v (t - t0) + d_t - d_{t0}` in frame `t`, rounded to the nearest pixel in each
frame on its own. In a scene that follows nothing the pointing part is zero and the same
code runs.

**No constant that assumes white noise.** A3's residual is not white (below). A straight
sum is scaled by the spread of that same sum measured over the scene's own voxels, so
correlation between frames or across pixels leaves a path's null spread at one. A voxel
with no residual adds nothing and is not counted; a path's spread is carried to its count
of frames through the measured frame-to-frame covariance; a path with fewer than 0.6 of its
frames taking part has no score. B's best sum is scaled by the spread of B's own output
among voxels whose best path has the same frame count.

**The per-scene input-selection rule: one input per scene.** A1 is the input when there is no cloud and fails under
cloud; A3 holds cloud and keeps less of a target. A method is not told which scenes have
cloud, so `track_integration.pick_arm` chooses from A1's own score. A cloud's residual clutter in
A1 stays at the same ground position from frame to frame and is wider than one point;
read noise does neither. Two statistics, each against the spread of the frame-to-frame
difference at the same ground position:

- **Frame ratio**: a frame's own spread over the spread of its difference with the next
  frame, median over frames. Noise independent between frames gives `1 / sqrt(2)` =
  0.7071; residual clutter over a large share of the frame raises it. Limit 0.72.
- **Residual-clutter pairs a frame**: pairs of voxels 8 px apart along a row or column that both
  pass 4 times the difference's spread, mean over frames. This counts strong residual clutter on
  a small share of the frame. Limit 100.

The scene takes A3 when either statistic passes its limit, or when a statistic could not be
formed, and A1 otherwise.

**What it returns** (`IntegratedScore`): for each voxel that has one, the integrated score,
in the sensor's frame, on the residual's grid, with the stage's own valid mask; and for every
candidate detection, the frames its sum used and its path's position in each.

## What it was built on

The residual sets of `layered_v2_512x512x64` (`docs/data.md`), split by scene index: 0 to
599 the validation set (the record's "development"), 600 to 2399 a test set of this stage
(the record's "held out"), 2400 to 2999 a second test set (the record's "reserved").
Constants were chosen on validation scenes only, each listed in the config with the values tried:

- **The largest speed searched, 1.5 px/frame**, chosen on validation scenes 0 to 79 by
  S9's median recall on A3 at each scene's per-scene T_1 (defined below): 1.0 gave 0.655, 1.5 gave 0.675, 2.0
  gave 0.670, 2.5 gave 0.668. The bank's size and S9's cost grow as the square of the speed
  (A3 S9, median seconds a scene on one core: 27, 54, 90, 157)
  (`configs/gate/track_integration.yaml`).
- **The input-selection rule's two limits**, chosen on all 600 validation scenes. The frame ratio read
  0.7027 to 0.7063 on the 110 scenes with no cloud and 0.7316 or more on the 490 with cloud;
  every limit tried inside that gap gave the same choice, and 0.72 is near its middle. Scenes
  with no cloud made at most 8.34 residual-clutter pairs a frame, and every cloud scene on which A1
  alone fails made 1702 or more; 100 is near the middle of that gap on a ratio scale
  (`configs/gate/track_integration.yaml`). A first rule, a ratio of A1's spread to A3's with a
  limit chosen on 80 scenes, gave A1 to some one-layer scenes on which A1 detects nothing, and
  was replaced before any test scene was scored.

The code was then frozen. N, S5 and S9 were run once on the test scenes 600 to 2399, and
all five integrators once on the test scenes 2400 to 2999. S17 and B were run on
validation scenes 0 to 199 and on the test scenes 2400 to 2999 only.

## What it has been measured to do, and on what

**How it is scored.** As the front end (`docs/front_end.md`): candidate detections (the
record's "marks") are local maxima within 2 px, true positives when within 2.0 px of a
target's recorded position, with the 12 px edge rule; a scene's per-scene T_1 (the record's
"own T_1") is its score at one false positive (the record's "off-target mark") per frame;
recall is of counted visible target-frames (a target-frame is one target in one frame). One
class of detection is added. A false positive is **beside a track** when its
own path passes within 2.0 px of a target in some other frame its sum used: a sum that
crosses a target lights up around it. Two matching rules are reported. **Strict** counts every
detection off a target as a false positive. **Track-aware** sets detections beside a track
apart and counts them as neither true nor false positives; it needs ground truth, so a fielded
detector cannot use it. Tables lead with track-aware; for N the two are equal. A
**subset-level** threshold (the record's "pooled" threshold) is one for a whole subset of
scenes, target-present and target-absent together, at one false positive per frame over the
subset: what a fielded detector with one threshold would have.

**The test scenes 2400 to 2999, the input-selection rule, track-aware, a subset-level
threshold per subset** (`TI-all`, "Pooled over the group"; each cell the recall at the
subset's T_1; the first column
gives T_1 in sigma and recall over all 600 scenes at one threshold):

| Integrator | All 600 scenes: T_1; recall | No cloud, ground-stabilized / target-following | One layer, ground-stabilized / target-following | Two layers, ground-stabilized / target-following |
|---|---|---|---|---|
| N (front end alone) | 30.1; 0.045 | 0.996 / 0.995 | 0.056 / 0.003 | 0.000 / 0.000 |
| S5 | 14.0; 0.484 | 0.994 / 0.993 | 0.551 / 0.565 | 0.204 / 0.155 |
| S9 | 16.1; 0.539 | 0.994 / 0.993 | 0.611 / 0.642 | 0.262 / 0.194 |
| S17 | 18.3; 0.565 | 0.993 / 0.991 | 0.637 / 0.686 | 0.299 / 0.202 |
| B | 12.9; 0.621 | 0.978 / 0.978 | 0.677 / 0.701 | 0.345 / 0.332 |

At one threshold for all 600 of these test scenes the front end alone detects 0.045 of
visible target-frames, because a few cloud scenes set the threshold for all. A sum pulls those scenes
in: with S9 the share is 0.539 and with B 0.621. With no cloud the answer is A1's and a sum
adds nothing.

**Per scene, the three splits agree** (`TI-all`, "Median recall at own T_1", input-selection rule,
target-present scenes). S9 with one cloud layer: validation set 0.722 (ground-stabilized)
and 0.712 (target-following), scenes 600 to 2399 0.698 and 0.695, scenes 2400 to 2999 0.700
and 0.739. Over all target-present scenes, N reads 0.313,
0.306 and 0.279 on the three splits and S9 0.642, 0.628 and 0.635. On scenes 2400 to 2999 S17
reads 0.686 and B 0.684. At a split-level threshold over every scene of a split, S9 has T_1
16.1 and micro-averaged recall 0.564 on the validation set, 15.2 and 0.578 on scenes 600 to
2399, 16.1 and 0.539 on scenes 2400 to 2999. Targets detected (with a detection in at least
half of their counted visible frames) with S9: 0.619, 0.619 and 0.615, against 0.397,
0.387 and 0.365 for N (`TI-all`, "Share of targets found").

**B's and S17's lead rests on track-aware matching** (`TI-all`, "Strict beside
track-aware", input-selection rule, scenes 2400 to 2999). Median per-scene T_1, strict
against track-aware, with no cloud
(ground-stabilized): S9 11.2 against 5.5, S17 19.6 against 5.6, B 60.2 against 4.6. With one
layer: S9 11.1 against 10.0, S17 14.1 against 10.5, B 30.5 against 7.6. A longer or bending
path crosses more targets and lights more voxels beside them. A later stage compared with B
is compared under track-aware matching; with S9 it can be compared under either.

**Where it stops.** With two layers one threshold detects 0.155 to 0.345 of target-frames with a
sum, and none without one (scenes 2400 to 2999, above). On validation scenes, A3 with S9 has a
recall of 0.048 over target-frames whose peak signal is under 2 sigma and 0.140 over those at 2
to 4 sigma, against 0.771
over 8 sigma; by the target's mean ground speed, 0.416 under 0.5 px/frame and 0.771 over 1.0
(`TI-dev`, "A3: recall ... by light" and "by mean ground speed").

**The input-selection rule, per index range** (`TI-all`, "The pick, ..."). It gave A1 to every
scene with no cloud: 110 on the validation set, 364 on scenes 600 to 2399, 106 on scenes 2400
to 2999. It gave A3 to every cloud scene but one: 490
of 490, 1435 of 1436, 494 of 494. The one is test scene 1483, a target-absent one-layer
scene whose frame ratio read 0.7106 with no residual-clutter pairs; A1 alone had a per-scene T_1 of
4.6 there, a
no-cloud value, so the rule took the residual at its word
(`docs/results_data/track_integration/handoff_0015_ws5-p5-2_held-out-and-reserved/p5_2_pick_misses_heldout.txt`). On no scene of any split did the residual-clutter-pairs statistic alone send a
scene to A3. The highest frame ratio with no cloud over the three splits was 0.7072 (scenes
600 to 2399), against the limit of 0.72; the lowest among cloud scenes on which A1 alone has a
per-scene T_1 over 20 was 0.7658 (validation set), 0.7939 (scenes 600 to 2399) and 0.7791
(scenes 2400 to 2999).

**What the front end made of the noise** (`TI-dev`, "Item 6", target-absent validation
scenes, medians). A3's residual is correlated between frames, negatively: -0.208 at lag 1 and -0.096
at lag 2. Between neighbouring pixels it is 0.239 along rows and 0.250 along columns. Its
frame standard deviation falls from 1.075 to 0.876 as the frame's fractional shift goes from
under 0.1 px to 0.4 to 0.5 px. A1 with no cloud is close to white: lag-1 correlation -0.005.
The stage's measured scale holds the per-scene T_1 of a white-noise volume, carrying each scene's
valid mask, at 4.4 to 5.7 for every integrator and input (`TI-dev`, "own T_1 of the absent
scene beside the white-noise volume").

**The null distribution rises under cloud.** On target-absent validation scenes, A3 with S9 has a median
per-scene T_1 of 9.1 with one layer and 12.9 with two (ground-stabilized), against 5.7 with no cloud and
about 5.5 on the white-noise volume (`TI-dev`). What A3 leaves of a cloud holds together from
frame to frame, so it sums as a target does.

**Cost** (`TI-dev`, "Item 9", validation-set run, one core a scene at eight workers, medians):
S5 and S9 together on A3 65.0 s a scene, S5, S9 and S17 together 175 s, B 89.7 s, N 0.5 s.

## What is known to be wrong with it

- **It searches speeds up to 1.5 px/frame.** The synthetic targets move at a mean of 0.25 to
  1.5 px/frame with an instantaneous cap of 2.0. A faster target is summed along no path
  that follows it. Raising the limit adds paths that noise lines up along and costs as the
  square of the speed; it was not tried above 2.5 px/frame.
- **Its best numbers need ground truth to read.** B and S17 lead only under track-aware matching.
  Strict, a detection beside a track is a false positive, and with no cloud B's strict
  per-scene T_1 is many times its track-aware one.
- **One threshold still misses most target-frames of two-layer scenes**: recall 0.155 to 0.345 over target-frames on
  the test scenes 2400 to 2999, by mode and integrator.
- **The input-selection rule's limit of 0.72 holds for this front end's A1**, whose noise is independent
  between frames by measurement. A front end whose A1 noise is correlated between frames moves
  the statistic's no-cloud value and needs the limit chosen again. A cloud that does not move is removed
  by A1's median and read as clear (scene 1483). The pairs limit is in pairs a frame and was
  chosen at this frame size.
- **Not run on chips, nor with a threshold a stage sets for itself.** Every number is per
  512 x 512 scene with thresholds from ground truth. Tracks that last a scene are not formed;
  detections are per frame.
- **S17 and B have no numbers on scenes 600 to 2399**; their validation-set numbers are on
  scenes 0 to 199.
- **Stage 3 does not use it**, and nothing downstream reads an integrated score.

## Run it

```bash
# score N, S5, S9 with the input-selection rule on scenes 0 to 599 of a residual set (synthetic: reads ground truth)
python scripts/data/score_track_integration.py --data-dir $LSL_DATA_ROOT/layered_v2_512x512x64 \
    --residual-dir $LSL_DATA_ROOT/layered_v2_residual_512x512x64 --indices 0-599 \
    --split development --out-dir <run>/score_dev --workers 8 --integrators N S5 S9
```

The scorer writes a per-scene file as it goes and aggregates it at the end; `--summarize-only`
aggregates again with nothing run. On scenes without ground truth, call the module directly:
`track_integration.matched_score` on a residual and its valid mask, then
`track_integration.integrate` with the record's `shifts_px`, and `pick_statistics` and
`pick_arm` on A1's score for the choice of input.
