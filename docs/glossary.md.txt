# Glossary

The pages of this package use standard machine-learning, statistics, and
computer-vision terms. Some older text, and many names in the code and in the
result files, use project words for the same things. This page gives, for
each such word, what it means in this project and the standard term the pages
use now. Where a page quotes an older word, it gives the standard term and
puts the older word beside it once, as "the record's" word. This page is the
one place that keeps the older words on purpose, so that a reader who meets
one in a file name, a column, a log, or an older document can look it up.

## Words used here with another meaning than the standard one

| Older word | What it means in this project | Standard term used now |
|---|---|---|
| epoch, in the Stage 3 chip trainer | Under `train_order: permutation_stream` (the T4 and T10 configs), 1800 chips, 225 optimizer steps at batch 8, whatever the training set's size; without those keys, one pass over the training set. It is one pass over the training set only on the 1800-chip set; 150 of them on the 31 001-chip set are 8.7 passes. | Optimizer steps, with passes over the training set (epochs) beside them where that helps: "33 750 steps (8.7 epochs of the 31 001-chip training set)". Where the older unit must be named, it is "an interval of 225 optimizer steps" at first use and "interval" after that. It is not the period between saved checkpoints: numbered checkpoints are saved every 5 intervals. `ep135`, `num_epochs`, and `epoch_chips` are identifiers and stay; a checkpoint named `ep135` is the one saved after interval 135 (30 375 steps) of its run. |
| held-out, held out, for indices 600 to 2399 | The range a non-learned stage is scored on once, and the range Stage 3 trains on. | The range by its role for the stage in question: the training set (indices 600 to 2399) of a learned stage; the test set of a non-learned stage that was scored on it once with its code frozen. Never "held-out" for data a model trains on. |
| pooled, of a metric | Recall computed over all target instances of a split together, at one threshold for the split. | Micro-averaged recall at the split-level threshold. "Pooling" keeps its sense of a network operation. |
| arm | Three things: the input given to the Stage 3 model; a variant of the front end (A1, A3, A4, A5); a training run or experimental condition in general. In machine learning an arm is a bandit's action. | By sense: input configuration (Stage 3); method variant (front end, A1 to A5); run, or experimental condition (a comparison). Where the older "arms" are the front-end variants together with the baselines R0 to R2, the set is "the methods", and R0 to R2 are baselines, not variants. |
| gate | The Stage 1 model, which proposes 128 px regions. In machine learning a gate is a multiplicative gating unit. | The Stage 1 region-proposal model, or Stage 1, or the proposal model. The package `localizer.gate`, the checkpoint `gate_A_stem2_bs1_ep42`, and the config folder `configs/gate/` keep their names. |

## Project words for concepts that have a standard name

| Older word | What it means in this project | Standard term used now |
|---|---|---|
| reserved chips, scenes, block (indices 2400 to 2999) | Nothing is tuned or trained on it; a stage reports on it once, with weights and threshold frozen. | Test set. |
| development chips, scenes, split (indices 0 to 599) | Checkpoints, thresholds, and design choices are selected on it. | Validation set. `dev` and `development` stay in identifiers. |
| mark | A local maximum of the logit map within 2 px, in one frame. At or over the threshold it is what the scorer counts. | Candidate detection before the threshold; detection at or over it. |
| off-target mark | A detection farther than 2.0 px from every target's recorded position. | False positive. "Off-target marks per 16 chip-frames" are false positives per 16 chip-frames. |
| a target-frame found; a model that marks a share of target-frames | A visible target instance in one frame with a detection on it; the share of those detected. | True positive; recall, with what it is computed over (see target-frame below). |
| caught, lost groups; caught rate | Detected and missed target groups; the share of target-present scenes with at least one occupied scoring cell (64 px, 8 x 8 to a 512x512 scene) predicted positive. | Detected, missed (true positives, false negatives); scene-level recall. |
| a cell flagged; false firing; flood | A cell the Stage 1 model predicts positive; positive predictions on cells without a target; a scene on which most cells are predicted positive. | Predicted positive; false positives; a high false-positive rate, with the number. |
| mean chip recall at own `T_1` | The mean over chips of each chip's recall at that chip's own threshold. | Macro-averaged recall over chips, each at its per-chip threshold. |
| `T_1`, split `T_1`, own `T_1` | The logit threshold at which a set of chips gives one false positive per 16 chip-frames, which is one per 512x512 scene-frame; taken over a whole split or over one chip. | The operating threshold at 1 false positive per scene-frame, split-level or per-chip. The symbol `T_1` stays as its name once defined. It is not the training set T1 (below). |
| recall against the budget of off-target marks | Recall as the threshold moves, against false positives per frame. | An FROC curve: recall against false positives per frame. |
| chosen weights; how the weights are chosen | The checkpoint of a run picked by a statistic on the validation set. | Selected checkpoint; checkpoint selection. |
| second cycle | A further 150 intervals from the first run's last weights, with the learning rate set back to its starting value. | A warm restart, with its step count. |
| first cycle; cycle | The run a warm restart starts from; either of the two runs. Each is a separate run with its own optimizer and seed, so it is not a cycle of one cyclic schedule. | The first run; the warm restart. The CSV column `cycle` stays. |
| plateau run, plateau schedule | A run under `ReduceLROnPlateau`. | A run with the `ReduceLROnPlateau` schedule. |
| anneal, annealed arm | The learning rate falling exponentially from 1e-3 to 1e-5 over the run. | Exponential learning-rate decay. The config value `exponential_anneal` stays. |
| mean of logits, of two or three models | The logits of separately trained models averaged before the threshold. | An ensemble by logit averaging. |
| multi-input model, M | One network whose first convolution takes five channels: the raw chip, two residuals, two valid masks. | The 5-channel early-fusion model. `M` and `raw_a3_a1` stay as names. |
| single-input model; multi-input arm, for `raw_a3` | A model whose first convolution takes one channel; the 3-channel configuration `raw_a3`. | Single-channel model; the 3-channel early-fusion input configuration. In general "multi-input" is "early-fusion", with the channel count. |
| residual model | A model whose input is a front-end residual. It reads as a residual network. | A model trained on a residual input, or "the A1 model", "the A3 model". |
| fixed rule, reference rule, fixed reference, fixed stage, nothing learned | A method with no trained parameter, scored beside a learned one or used as a stage. | Non-learned baseline; non-learned stage. |
| rule, rules, reference, references, alone, for R0, R1, R2, N on A1, N on A3 | The non-learned methods scored beside a model. | Baseline, baselines. |
| track integration | A non-learned stage that sums a residual along candidate target paths before any threshold. | Track-before-detect, named at first use; the component keeps its name after that. |
| launch, as in "judged on more than one launch" | One training run from one seed. | Run; repeated runs with different seeds. |
| tracked scene, followed target | A scene whose line of sight follows one target. In computer vision tracking is the association of detections over time. | Target-following scene (rate-tracked pointing). "Tracking" keeps its sense of associating detections over time. `tracked` in identifiers stays. The followed target keeps its name (below). |
| budget, alone; mark score | The false-positive rate a threshold is set for; the logit at a candidate detection. | The false-positive rate, with its unit; detection score. |
| group `T_1`, pooled threshold, whole-split `T_1`, group-level threshold; pooled by | A threshold taken over a group of chips or scenes; grouped by. | Subset-level or split-level threshold; grouped by. A threshold is not an average, so it is never "micro-averaged". "Group-level" is not used for a threshold, since a group is a target. |
| counted region | The voxels a metric is computed over. | Evaluation region. |
| hit, hits, for a target-frame | A target-frame with a detection on it. | True positive. A cosmic-ray hit keeps its name (below). |
| chip passes; kept epochs, kept checkpoints | Chips processed in training; the checkpoints a run saved. | Training samples seen; saved checkpoints. |
| light of a target, light band | The target's peak signal in the frame, in read-noise sigma. | Peak signal, in read-noise sigma; peak-signal band. It is not called an SNR, since the noise it is divided by is the read noise alone. |
| group, for a set of scenes or chips | A subset by cloud-layer count, pointing mode, or the like. | Subset. "Group" is kept for a target (below). |
| marked chip, drawn more often | A chip an index column flags, drawn `oversample_factor` times for each draw of another. | A chip flagged for oversampling; oversampled. |
| pick, the pick | The rule that selects A1 or A3 for a scene. | The per-scene input-selection rule. |
| walk, probe | The path from scenes to a scored model run end to end on a small set; a short timed or diagnostic run. | End-to-end run; diagnostic run. A linear probe is another thing and is named in full. |
| loss, losses, for targets not detected; loss decomposition; residual loss | The target groups an end-to-end evaluation missed; their breakdown by the stage that missed them; the missed targets that remain after a change. | Missed targets (false negatives); breakdown of missed targets by stage; remaining missed targets. "Loss" is kept for the training objective. |
| anchor, for a measurement a rerun is checked against | A measurement or configuration that a later run is compared with. | Reference measurement or reference configuration. In detection an anchor is an anchor box. |
| truth, alone | The ground-truth mask or the targets' recorded positions. | Ground truth. |
| flag, flags, flagging, flag rate; fire, fires, firing | A positive prediction of a model or a baseline, and the share of cells predicted positive; in the front end's artifact step, a pixel taken for an artifact. | Positive prediction; predicts positive; positive-prediction rate, and false-positive rate where the cells hold no target. For the artifact step: a pixel classified as an artifact. |
| pool, pools, pooling, of results | Results of several scenes or chips taken together. | A metric taken over several scenes or chips is micro-averaged; a threshold taken over them is set over the subset. Pooling keeps its sense of any spatial or temporal reduction of an array, into cells or chips included. |
| show rate (`group_show_rate`) | The share of ground-truth target groups with at least one of their voxels a background-subtracted voxel of the registered-residual baseline (`localizer.gate.registered_residual`). | Not replaced: a page that uses it states what it computes, as here. The key `group_show_rate` stays. |
| look-alike; terrain feature that looks like a target | Terrain or other clutter that a detector can take for a target. | Distractor. |
| reject, classifier rejects, of a true target | A target group with a proposed chip that the classifier scored negative on every proposed chip. | False negatives at the classifier. The JSON keys (`stage2_reject`) keep their words. |

## Names that stay, and what they mean

| Name | Meaning |
|---|---|
| residual (A1, A3) | The front end's output: the input frames minus its prediction of the background, in read-noise sigma. This is the statistical sense of the word. A page that also discusses residual connections calls those residual blocks or skip connections. |
| front end | The non-learned preprocessing that suppresses background before Stage 3 and track-before-detect. |
| target-frame | One ground-truth target in one frame: the instance that frame-level recall is counted over. "Counted visible" says which instances enter the denominator: visible, and 12 px or more from the scene's edge. |
| target, group | Two meanings, and a page says which it means at first use. For Stage 1 and the classifier: a 3D connected component of the ground-truth mask, which can hold more than one mover. For the front end, track-before-detect, and Stage 3: a target of the scene record, counted at its recorded position in each frame (`docs/architecture.md`, "What "region" and "target" mean"). |
| chip | A 128x128x64 crop of a scene, as in remote sensing. |
| cell | One 128 px square of the grid a scene is cut into; a chip is cut at a cell. Stage 1's per-cell measures use another square, the scoring cell: 8 x 8 scoring cells of 64 x 64 px on a 512x512 scene (`docs/gate.md`). |
| T1, T4, T10 | The training sets of 1800, 11 625, and 31 001 chips (`docs/data.md`, "The training chip sets, T4 and T10"). Written with the chip count at first use, and never beside the threshold `T_1` without both being defined. |
| Block A, Block B | The two parts of the training chip sets: chips of scenes 600 to 2399, and chips of the new scenes 3000 to 5999. |
| block, for an index range | A contiguous index range of scenes and the chips cut from them. A page may say "index range" or "block"; the chip cutter's `--block` flag, the config keys `block_a` and `block_b`, and the messages of the chip cutter and of the Stage 3 data reader and trainer say block. Block A and Block B are the two ranges of the training chip sets; B01, B02, and so on name sub-ranges of Block B. |
| raw region, `a1_and_a3` | Evaluation regions: the voxels a metric is computed over. |
| present, absent (scenes and chips) | Target-present and target-absent: positive and negative samples. |
| smoke | A smoke test: the real command on a tiny input. |
| stage | One model or non-learned step of the cascade. |
| followed target | In a target-following scene, the target the line of sight follows. The pages use this one phrase for it. |
| strict, track-aware | The two ways track-before-detect's detections are matched to ground truth (`docs/track_integration.md`): track-aware sets apart detections beside a track and counts them as neither true nor false positives; strict counts every detection off a target as a false positive. |
| hit (sensor) | A cosmic-ray hit: one pixel bright in one frame, a sensor artifact the front end corrects. |
| chip-frame | One chip in one frame: the unit a false-positive rate is stated per. Sixteen chip-frames cover one 512x512 scene-frame. |
| occupied, empty (cell or chip) | A cell or chip of a target-present scene that holds at least one ground-truth voxel, or none. An empty chip is not a target-absent scene's chip. |
| ground-stabilized | The pointing mode with the sensor's own motion removed, so the terrain is nearly still. It pairs with target-following. |
| stand-in | A small synthetic scene set made to differ from the training sets the way a provided set is expected to. |
| least-travel rule, parity rule, settle | Each a rule or event of one component, defined where the component is described: the least-travel rule of the front end's alignment (`docs/front_end.md`); the parity rule of the scene generator, by which a scene's index makes it target-absent (`idx % 4 == 3`, `docs/data.md`); the settle of the Stage 1 trainer's checkpoint selection (`gate_settle_min_epoch`, `docs/gate.md`). |
| precision ladder, L0 to L3; rung, lever | A cumulative series of Stage 1 ablation runs (`docs/results.md`, `docs/history.md`). A rung is one step of it and a lever one intervention. |
| S-raw, S-A1, S-A3, M, E3 | Row names of the Stage 3 test-set tables (`docs/results.md`, `docs/segmenter.md`), defined beside the tables: the single-channel models on the raw chip, the A1 residual, and the A3 residual; the 5-channel early-fusion model; and E3, an ensemble of those three single-channel models by logit averaging. E3 is not called a baseline. |

## Printed and written text that keeps the older words

Some lines a program prints or writes keep an older word because a test, a
config's regular expression, or a page that quotes the line matches on its
text, or because later runs are compared with the record's files by it. They
stay as they are, and this table gives the standard term for each.

| Text as printed or written | Where it comes from, and what reads it | Standard term |
|---|---|---|
| `lenient=`, `loss:`, `S2-reject=`, `of loss`, in the per-target recall line | Printed by `localizer.pipeline.per_target_recall` for each Stage 1 model, and for the registered-residual baseline under `--proposer registered_residual`; `docs/runbook.md` quotes the line. | `lenient`: centroid-chip recall, the share of target groups whose centroid chip is proposed and scored positive by the classifier. `loss`: the missed target groups (false negatives). `S2-reject`: false negatives at the classifier (Stage 2). `proposal-model-miss`: missed at the proposal step (by the Stage 1 model, or by the registered-residual baseline when it proposes). |
| `no proposal`, `flagged`, `proposer`, `classifier reject`, under `meta.loss_classes` | Written by `localizer.pipeline.per_target_recall` into its JSON with `--proposer registered_residual`; later runs are compared with the record's files. | Missed at the proposal step (no chip of the group was proposed); predicted positive; region-proposal method; false negative at the classifier. |
| `(<n> truth of <n> voxels)` in the `pos_weight =` line; the `# truth voxels` line | The line `scripts/segmenter/pos_weight.py` logs, which `docs/runbook.md` quotes; the comment line it writes into a config's generated `pos_weight` block, which is not edited by hand. | Ground-truth voxels. |
| `common region of <stem>`; `common region` in Markdown headings | The error and the table headings of `scripts/segmenter/score_chips.py`; `tests/segmenter/test_score_chips.py` matches the error. | Common evaluation region: the voxels where every baseline has a score and both residual input configurations have an input. |
| `block` in messages; `training block` | Four messages of `scripts/data/cut_training_chips.py` and two of `localizer.segmenter.chip_data`, matched by tests under `tests/synth/` and `tests/segmenter/`; the `training block` log line of `localizer.segmenter.chip_train`, matched by `tests/segmenter/test_chip_train.py`. | Index range (see block above). |
| `unknown proposer` | The error of `localizer.pipeline.proposers` for a name it does not know; `tests/pipeline/test_proposers.py` matches it. | Region-proposal method. |
| `[epoch <n>] wall train=<s>s dev=<s>s` | The Stage 3 trainer's log line (`localizer.segmenter.chip_train`); `epoch_regex` in `configs/run/run_tooling.yaml` and tests under `tests/run/` match it. | `epoch`: under `train_order: permutation_stream`, an interval of 225 optimizer steps (the epoch row above). `dev`: the validation chips. |

## Identifiers keep the older words

File, package, module, function, config-key, command-line, run, checkpoint,
and dataset names keep the older words, and so do the keys and column names
inside result files. Examples: `segmenter_m3_t10_c2_ep135`, `num_epochs`,
`epoch_chips`, `best_dev_micro_dice.pth`, `--reserved-range`,
`front_end_arms.py`, `arm_channels`, `localizer.gate`,
`threshold.frozen_T1_logit_exact`, `layered_v2_residual_128x128x64`.

The result files under `docs/results_data/` were copied unchanged from the
runs that wrote them, older words included. A page that quotes one names the
file's column as it is and gives the standard term beside it once.
