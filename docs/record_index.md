# Record index: names of the originating project's documents

**What this is.** Comments, docstrings, config headers and a few pages in this
package cite documents of the originating project by name: `spec_0005 Note 12`,
`handoff_0029`, `WS6 P6.2f`, `stage1_v0_6_design`. **The documents themselves
are in the originating project's repository and are not in this package.** This
page lists every such name that a search of the package finds, with one line on
what the document is and the page under `docs/` that carries what a reader here
needs from it. A section number after a name (`spec_0005 D15`, `brief_0011
section 2`) points inside that document; the page named here is the place to
read instead.

**Numbering here does not collide with it.** The receiving site numbers its own
specs, briefs and handoffs from 1001 (`spec_1001_...`, `handoff_1001_...`) and
its workstreams from WS101, with phases `P101.1` and on (`Specs/README.md`,
`Results-Handoffs/README.md`, `Planning/roadmap.md`). A name under 1001 or under
WS101 is always the originating project's and is listed below; a name from 1001
or WS101 on is always the receiving site's and is not.

How the originating project used the names: a **workstream** (`WS<n>`) is one
line of work, split into **phases** (`P<n>.<m>`, sometimes with a letter for a
phase added later, `P6.2f`). A **spec** or a **brief** says what a workstream or
a single piece of work is to do; specs carry decisions `D<n>`, numbered
**Notes** that amend them, and sections. A **handoff** closes a phase with its
results; a `handoff_brief_` closes a brief; a **session** file hands an open
phase over from one working session to the next. Result files a page cites are
copied unchanged under `docs/results_data/<topic>/<origin>/`, where `<origin>`
is the name of the handoff or session whose results they are.

## Workstreams and phases

| Name | What it is | Page |
|---|---|---|
| WS1 | One Python environment on the GB10 training nodes, importing the package from a shared working copy (spec_0001). | `docs/environment.md` |
| WS2 | The first layered-scene dataset and two non-learned baselines (spec_0002). Its sets were later replaced by WS4's. | `docs/data.md` |
| P2.1, P2.1a, P2.2 | The layered generator and a sample; its first amendment and a new sample; the two full sets generated and scored. | `docs/data.md` |
| WS3 | The [front end](glossary.md): non-learned background removal, scored beside the non-learned baselines, [residuals](glossary.md) written as datasets (brief_0013, brief_0014). | `docs/front_end.md` |
| P3.1, P3.1a, P3.2 | The front end's components and eight methods on the validation scenes; the alignment as the motion with the least travel; the frozen methods on the test scenes (indices 600 to 2399). | `docs/front_end.md` |
| P3.3, P3.4 | The front end on scenes that follow a [target](glossary.md), with the pointing path in front; the rest of the set scored and the A1 and A3 residual sets written. | `docs/front_end.md` |
| WS4 | Layered scenes with target-following, their 128 x 128 x 64 [chips](glossary.md), and the larger training chip sets (spec_0003, spec_0006). | `docs/data.md` |
| P4.1, P4.2, P4.3 | The generator changed to follow a target, and the chip cutter; the two target-following sets generated and scored; the training chip sets [T4 and T10](glossary.md). | `docs/data.md` |
| WS5 | Track-before-detect, the component named track integration: a non-learned [stage](glossary.md) that sums a residual along the paths a target could take (spec_0004). | `docs/track_integration.md` |
| P5.1, P5.1a, P5.2 | The stage on the validation scenes; the per-scene input-selection rule, which selects A1 or A3 for a scene; the frozen stage on the test scenes (indices 600 to 2399 and 2400 to 2999). | `docs/track_integration.md` |
| WS6 | Stage 3 trained on the layered chips as single-channel models and then as early-fusion models of several inputs, each beside a non-learned baseline (spec_0005). | `docs/segmenter.md`, `docs/results.md` |
| P6.1 | The chip loader, the chip trainer and scorer, `pos_weight`, the non-learned baselines on the validation chips, the repeatability check. | `docs/segmenter.md` |
| P6.2, P6.2a | The first two runs at a fixed learning rate, scored; the schedule with exponential learning-rate decay, with three runs paused part way. | `docs/segmenter.md` |
| P6.2b, P6.2c | Training on about four times the chips (T4); then the larger set (T10) and a warm restart with exponential learning-rate decay. | `docs/segmenter.md` |
| P6.2d | Animations of model output and candidate detections and voxels against the threshold. | `docs/segmenter.md` |
| P6.2e, P6.2f | One model given several inputs (`m3_t10`, five channels); its warm restart (`m3_t10_c2`), whose checkpoint after interval 135 (an interval of 225 optimizer steps; 30 375 steps) became Stage 3's weights. | `docs/segmenter.md` |
| P6.3 | The test chips (indices 2400 to 2999) scored once, with every threshold frozen from the validation chips. | `docs/segmenter.md`, `docs/results.md` |
| WS7 | Export v6 (brief_0019), built again as v6.1 (brief_0025) and as v6.2 with the kit for the terminal tool (brief_0026); this package is v6.2. | this package; `docs/external_scenes.md` |
| P7.1, P7.1a | The path from a provided scene set to a trained and scored Stage 3, run end to end on stand-ins, and the run tooling; scenes the front end refuses skipped, and the `raw` input configuration's chips cut without residuals. | `docs/external_scenes.md`, `scripts/run/README.md` |
| P7.2, P7.3 | The package's documents and the kit; the build and its validation. | this package |
| WS101 and on | The receiving site's own workstreams, not the originating project's. | `Planning/roadmap.md` |

## Specs

| Name | What it is | Page |
|---|---|---|
| spec_0001 | One environment on the GB10 training nodes (WS1). | `docs/environment.md` |
| spec_0002 | A layered-scene dataset at 512 x 512 x 64: terrain, cloud layers, targets, sensor artifacts, and what a method may be told about a scene (WS2). | `docs/data.md` |
| spec_0003 | Layered scenes whose line of sight may follow a target, and their 128 x 128 x 64 chips; a method is given the pointing path (WS4). | `docs/data.md`, `docs/external_scenes.md` |
| spec_0004 | Track integration, a non-learned stage that sums a residual along tracks (WS5). | `docs/track_integration.md` |
| spec_0005 | Stage 3 trained on the layered chips, three inputs side by side and then one model given several; its Notes add each later round, the test-set scoring, and the checkpoint selection (WS6). | `docs/segmenter.md`, `docs/results.md`, `docs/limitations.md` |
| spec_0006 | More training chips for the layered sets: every occupied [cell](glossary.md) of the training scenes, then new scenes cut only as chips (WS4 P4.3). | `docs/data.md` |

## Briefs

| Name | What it is | Page |
|---|---|---|
| brief_0002 | A register-and-subtract non-learned baseline with no fitted parameter, scored as a region-proposal method on the 512 x 512 swarm set beside the Stage 1 region-proposal model (the record's "gate"). It solved that set, which is why the layered sets exist. | `docs/history.md`, `docs/limitations.md` (C6) |
| brief_0011 | Whether a Stage 1 training step repeats between identical runs: a 300-step diagnostic run. It does not, and torch's deterministic settings do not make it; its section 2 lists the deterministic settings Stage 3's trainer can turn on. | `docs/segmenter.md`, `docs/limitations.md` |
| brief_0013 | The front end's first phases: background removal without training on the first layered sets (WS3 P3.1 to P3.2). | `docs/front_end.md` |
| brief_0014 | The front end on scenes that follow a target, and the residual datasets (WS3 P3.3, P3.4). | `docs/front_end.md` |
| brief_0015 | One working session for the close of WS6 P6.2 and the start of P6.2a. | `docs/segmenter.md` |
| brief_0016 | One working session for WS4 P4.3 and the first round of WS6 P6.2b. | `docs/data.md`, `docs/segmenter.md` |
| brief_0017 | One working session for the close of WS6 P6.2b and Block B of the training chips. | `docs/data.md`, `docs/segmenter.md` |
| brief_0018 | The figures of WS6's result, with a summary table and the cost of a model. | `docs/segmenter.md`, `docs/results.md` |
| brief_0019 | Export v6. brief_0025 built it again as v6.1, and brief_0026 as v6.2, this package, with the kit for the terminal tool. | this package |

## Handoffs

| Name | What it is | Page |
|---|---|---|
| handoff_0003 | WS2 P2.1: the layered generator, two non-learned baselines, and a sample. | `docs/data.md` |
| handoff_0004 | WS2 P2.1a: the first amendment built and a new sample. | `docs/data.md` |
| handoff_0005 | WS2 P2.2: the second amendment and the two full sets, scored with the non-learned baselines. | `docs/data.md` |
| handoff_0006 | WS3 P3.1: background removal without training, scored on the validation split. | `docs/front_end.md` |
| handoff_0007 | WS3 P3.1a: the alignment as the motion with the least travel, and the per-scene view. | `docs/front_end.md` |
| handoff_0008 | WS3 P3.2: the frozen methods on the test scenes (indices 600 to 2399), and the first A1 and A3 residual datasets. | `docs/front_end.md` |
| handoff_0009 | WS4 P4.1: scenes that follow a target, their chips, and a sample. | `docs/data.md` |
| handoff_0010 | WS4 P4.2: the two target-following sets, `layered_v2_512x512x64` and `layered_v2_128x128x64`, generated and scored. | `docs/data.md` |
| handoff_0011 | WS3 P3.3: the front end on target-following scenes. | `docs/front_end.md` |
| handoff_0012 | WS3 P3.4: the rest of the set scored and the residual datasets written. | `docs/front_end.md` |
| handoff_0013 | WS5 P5.1: track integration on the validation scenes. | `docs/track_integration.md` |
| handoff_0014 | WS5 P5.1a: the per-scene input-selection rule, which selects A1 or A3 for a scene. | `docs/track_integration.md` |
| handoff_0015 | WS5 P5.2: the frozen stage on the test scenes (indices 600 to 2399 and 2400 to 2999). | `docs/track_integration.md` |
| handoff_0019 | WS6 P6.1: the Stage 3 chip code, the non-learned baselines on the validation chips, and the readings a training run needs. | `docs/segmenter.md` |
| handoff_0020 | WS6 P6.2: the two first runs scored on the validation chips. | `docs/segmenter.md` |
| handoff_0022 | WS4 P4.3: the two training chip sets of the layered scenes. | `docs/data.md` |
| handoff_0023 | WS6 P6.2b: the T4 round scored on the validation and training chips. | `docs/segmenter.md` |
| handoff_0025 | WS6 P6.2d: four-panel animations, and candidate detections and voxels against the threshold. | `docs/segmenter.md` |
| handoff_0028 | WS6 P6.2c: the second round, on T10 and warm restarts, scored on the validation chips. | `docs/segmenter.md` |
| handoff_0029 | WS6 P6.2e: `m3_t10`, the first model given several inputs, scored on the validation chips. | `docs/segmenter.md` |
| handoff_0031 | WS6 P6.2f: `m3_t10_c2`, its warm restart, scored on the validation chips. | `docs/segmenter.md` |
| handoff_0033 | WS6 P6.3: the test chips (indices 2400 to 2999) scored once. | `docs/segmenter.md`, `docs/results.md` |
| handoff_0035 | WS7 P7.1: the path from provided scenes to Stage 3, and run tooling that ships. | `docs/external_scenes.md`, `docs/environment.md`, `scripts/run/README.md` |
| handoff_0036 | WS7 P7.1a: refused scenes skipped, and the `raw` input configuration's chips cut without residuals. | `docs/external_scenes.md` |
| handoff_0037 | WS7 P7.2: this package's documents and kit. | this package |
| handoff_0038 | WS7 P7.3: the previous build of this release and its validation from the transfer files alone. | `README.md`, `docs/environment.md`, `docs/runbook.md`, `docs/data.md`, `docs/limitations.md` |
| handoff_0043 | WS7 P7.3a: the second build of this release and its validation from the transfer files alone, after the pass that brought the shipped text to standard terms. | `README.md`, `docs/environment.md`, `docs/runbook.md`, `docs/data.md` |
| handoff_0048 | WS7 P7.3b: this package's build and its validation from the transfer files alone, after the shipped set's defects were mended and its text swept again. | `README.md`, `docs/environment.md`, `docs/runbook.md`, `docs/data.md`, `docs/limitations.md` |
| handoff_brief_0002 | brief_0002's result: the register-and-subtract baseline beside Stage 1. | `docs/history.md` |
| handoff_brief_0011 | brief_0011's result: the Stage 1 training step diagnostic run. | `docs/segmenter.md` |
| handoff_brief_0018 | brief_0018's result: WS6's figures, summary table and cost measurement. | `docs/segmenter.md`, `docs/results.md` |

## Session records

Each hands an open phase, or a piece of housekeeping, over from one working
session to the next.

| Name | What it is | Page |
|---|---|---|
| session_0020 | WS6 P6.2's state at its first hand-over. | `docs/segmenter.md` |
| session_0021 | WS6 P6.2a's state at the hand-over, with the paused runs' scores. | `docs/segmenter.md` |
| session_0023 | WS6 P6.2b's state at the hand-over. | `docs/segmenter.md` |
| session_0024 | WS6 P6.2c's state at the hand-over. | `docs/segmenter.md` |
| session_0026 | WS6 P6.2e's state at the hand-over, including the merge of the five-channel early-fusion model. | `docs/segmenter.md` |
| session_0027 | WS6's model animations gathered in one place. | `docs/segmenter.md` |
| session_0030 | WS6 P6.2f's state at the hand-over. | `docs/segmenter.md` |
| session_0032 | The early-fusion runs' animations, with a panel for each input. | `docs/segmenter.md` |
| session_0034 | WS6's last step: the promotion of Stage 3's weights and their manifest. | `docs/segmenter.md` |

## Earlier documents (before the numbered record)

The originating project's work on Stage 1 and the swarm datasets predates the
numbered record above; its documents are named by topic.

| Name | What it is | Page |
|---|---|---|
| stage1_v0_design, stage1_v0_5_design, stage1_v0_6_design, stage1_v0_7_design, stage1_v0_8_design, stage1_v0_9_design | The design documents of Stage 1's architecture rounds v0 and v0.5 to v0.9, at 128 x 128 and 1024 x 1024. | `docs/history.md` |
| stage1_v0_partial_results_handoff, stage1_v0_5_handoff, stage1_v0_6_handoff, stage1_v0_7_handoff, stage1_v0_8_handoff, stage1_v0_9_handoff, stage1_v0_7_v0_8_hybrid_rescore_handoff | The results of those rounds, and a re-scoring of the v0.7 and v0.8 hybrid Stage 1 models at 1024 x 1024. | `docs/history.md` |
| stage1_phase_a_retired_handoff | The first, retired line: a Mamba backbone over projected frames. | `docs/history.md` |
| stage1_day0_bank_baseline_handoff, stage1_day0_5_diagnostic_handoff, stage1_day0_6_perpixel_diag_handoff, stage1_day1_3d_learning_handoff | Hand-built motion features, optical flow, a per-pixel signal check, and a learned 3D stem with temporal collapse: all retired. | `docs/history.md` |
| stage1_hybrid_collapse_isolation_diagnostic_spec, stage1_hybrid_collapse_isolation_diagnostic_handoff | Which setting causes the hybrid Stage 1 model's collapse on target-absent scenes at 1024 x 1024. | `docs/history.md` |
| stage1_gatediag_512_phase2_handoff | The move to 512 x 512 as the measurement scale. | `docs/history.md` |
| stage1_v0_10_stabilization_ablation_spec | The v0.10 experimental conditions at 512 x 512, whose condition A (the record's "Arm A") is the shipped Stage 1 recipe. | `docs/gate.md`, `docs/history.md` |
| stage1_gate_viability_system_handoff | Stage 1 scored per cell and through the classifier end to end: the system verdict. | `docs/gate.md`, `docs/classifier.md`, `docs/results.md` |
| stage1_gate_precision_ladder_512_spec, stage1_gate_precision_ladder_512_handoff | Cheap levers on Stage 1's precision at 512 x 512 (padding, stem stride, cell-focal loss); the L3 recipe. | `docs/gate.md`, `docs/history.md` |
| multi_target_swarm_128_dataset_spec, multi_target_swarm_1024_v2_dataset_spec | The specs of two swarm datasets. Both ship, in `docs/specs/`. | `docs/data.md`, `docs/specs/` |
| multi_target_swarm_1024x1024x64_dataset_spec | The first 1024 x 1024 swarm dataset's spec, replaced by the v2 spec above. | `docs/data.md` |
| multi_target_swarm_1024_dataset_handoff, multi_target_swarm_1024_v2_dataset_handoff | The generation records of those 1024 x 1024 sets. | `docs/data.md` |
| export_reorg_spec, export_v1_handoff | The reorganization of the repository for export, and the record of the previous package. | `README.md`, `docs/environment.md` |

## Notes and validation records

| Name | What it is | Page |
|---|---|---|
| recon_2026_05_16_reorg | A read-only inventory of the early code, runs and data, made before the repository was reorganized; it records the Day 2 comparison as a null result. | `docs/history.md` |
| recon_2026_11_05_stage1_export_report | A read-only survey of the Stage 1 and classifier code, runs and data before the first export, including which software each run used. | `docs/environment.md`, `docs/data.md` |
| v0_7_step11_measurement | Notes of the v0.7 round: memory and parameter measurements of Stage 1 at 1024 x 1024 with each stem stride, and the runs' behaviour. | `docs/environment.md`, `docs/architecture.md` |
| validation_2026_11_05_export | The validation of the first export on an x86-64 workstation: tests, reproduction of every Stage 1 and classifier number, timings. | `docs/environment.md`, `docs/results.md` |
| validation_2026_11_06_snapshot | The fresh-host validation of the previous package's snapshot: the from-source build, training timings, test counts. | `docs/environment.md` |
