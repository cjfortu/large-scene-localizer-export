# Roadmap

State file for this repository. Anyone picking up work reads this first to find out
where the project stands, what is next, and what is blocked.

**Update rules.** Update this file at the end of every phase, in the same commit as the
handoff: the status, the date, the commit, and the handoff's name. If a phase turned up
something that changes a later phase, write it in that later phase's notes. A build
task writes status; a planning task writes reviews, acceptances, and the Next cell
(`Planning/conventions.md` section 2).

**Keep it short.** Every task reads this file whole. It holds state: what exists, what
is open, what is next. A status cell is the date, the commit, one or two sentences of
result, and the handoff. A change-log row is at most two sentences.

Status vocabulary: `not started`, `spec drafted`, `spec approved`, `in progress`,
`blocked`, `complete`.

---

## Where we are

| | |
|---|---|
| **Date** | Set by the first task. |
| **Current** | The repository is the restored package and nothing else. No environment has been built here, no test has run here, no dataset is on disk here, and no weight file exists here. Everything `docs/` reports was measured elsewhere, on synthetic scenes. |
| **Next** | WS101 P101.1, then P101.2 (below). Then WS102, which needs a spec first. |
| **Blocked** | Nothing. |

---

## System state

What the package held when it was built. The pages named are the record; where this
table and a page disagree, the page wins. This file uses standard terms;
`docs/glossary.md` maps the older project words that identifiers still carry.

| Stage | Package | State |
|-------|---------|-------|
| 1 | `localizer.gate` | The region-proposal model, a CNN + Mamba hybrid, measured in front of the classifier on synthetic 512 x 512 scenes. `docs/gate.md`. Its weights are a manifest only. |
| 2 | `localizer.classifier` | Measured behind Stage 1, end to end. `docs/classifier.md`. Manifest only. |
| 3 | `localizer.segmenter` | `VolumetricUNet` given a 128 x 128 x 64 chip and the front end's A1 and A3 residuals with their valid masks, trained on synthetic layered scenes: the 5-channel early-fusion model. Manifest `checkpoints/segmenter_m3_t10_c2_ep135.json`, which also holds the threshold frozen for those weights; `ep135` is a checkpoint index and not a count of epochs (`docs/glossary.md`). Not integrated behind Stage 1 and the classifier. `docs/segmenter.md`. |
| Front end | `localizer.gate` | Non-learned preprocessing that suppresses background: artifact correction, a terrain alignment, a predictor fitted to each scene. Writes the A1 and A3 residuals (the input frames minus the predicted background) that Stage 3 reads. Translation only; needs ground that every frame of a scene shares. `docs/front_end.md`. |

The measured results, each with its file, are `docs/results.md`. What is known to be
wrong or unmeasured is `docs/limitations.md`. Three things there bear on the first work
here: no model was trained or scored on targets faster than 2.0 px/frame; nothing has
seen a real background; and the synthetic test chips have been read once for the shipped
Stage 3 model, so they cannot serve a further selection for it.

---

## Workstreams

| WS | Name | Spec | Status |
|----|------|------|--------|
| WS101 | Bring-up: the repository, the tools' rule files, one environment, one smoke | none; its phases and exit criteria are below | not started |
| WS102 | Stage 3 on real scenes with injected targets | to be drafted by planning with the owner, as `Specs/spec_1001_...` | not started |

### WS101: Bring-up

No spec. Each phase is one build task, reviewed in a planning task.

| Phase | Deliverable | Exit criteria | Status | Handoff |
|-------|-------------|---------------|--------|---------|
| P101.1 | The repository restored on the git server, the two working copies, and the rule files checked against the installed tool | (1) The repository arrived by a push of the tree as transferred, with names ending in `.txt`. The names are restored in a clone (`README.md`, "Restoring the transferred tree"): the restore script prints `PASS`, which checks every file against both manifests; the copied script is deleted; and the restore is committed whole and pushed, the first commit made here. `PROVENANCE.md`'s two tree hashes are checked in throwaway copies of the commit before and the commit after the restore (`git archive <commit> | tar -x -C <new folder>`), never in a clone: the page's last step deletes `.git`. `git rev-parse HEAD^{tree}` is not either hash, since it covers three files the page leaves out. (2) The tool in use, its version, the version of the terminal tool it runs, and the model names it lists are recorded in section 4 of the conventions. (3) In the terminal tool: a planning clone and an implementation clone exist, each with its `CLAUDE.local.md` line (conventions section 2); a new session in each states its role, and has `CLAUDE.md` and the two always-on rules of `.claude/rules/` in context; a session that reads a file under `src/` has the code rule loaded and one that reads only a document does not; each of the six skills starts by name; the three agent definitions are listed. (4) The model for subagents is set in `.claude/settings.json` as section 2 of the conventions says, to the model the owner names, and a subagent started from a session reports that model and high effort; or the owner has said subagents stay on the session's model. (5) Where Cline is used: the Rules panel lists every file of `.clinerules/`; a new task shows the always-on rules in effect; a task that opens a file under `src/` shows the conditional code rule applied and one that opens only a document does not; each workflow starts by name. The owner may say Cline is not used here, and then this criterion is recorded as not run. (6) What does not hold in (3) to (5) is fixed in the rule files themselves and listed. (7) The owner has written section 3.3 of the conventions, or has said it stays empty. | not started | |
| P101.2 | One environment on one workstation, the suite, one Stage 3 smoke on its GPU, and section 4 of the conventions filled | (1) The env is built by `docs/environment.md`, Tier 0 with a CUDA build of torch, and what differed from that page on this operating system is listed. (2) The CPU suite's counts are recorded beside the counts `README.md` states, and every difference is explained. (3) The `gpu`-marked tests run on the GPU the owner named, counts recorded. (4) The Stage 3 smoke of `docs/runbook.md` runs on that GPU, launched with `scripts/run/launch_run.py`: every loss finite, peak memory and step time recorded, `job_record.json` and `run_status.py` reading that GPU correctly. (5) Section 4's table is filled with the owner, the row on reaching another workstation from a test and not from belief. | not started | |

Optional, beside P101.2 and the owner's to take or leave: a known-answer check on the
synthetic scenes. Regenerate the first scenes of the layered set and compare their
hashes with the shipped list; then, at more cost in disk and hours, regenerate the
validation scenes and reproduce the non-learned baselines' table. `docs/data.md` has the
sizes and what was found when this was tried on other machines; `docs/runbook.md` has
the commands.

### WS102: Stage 3 on real scenes with injected targets

What the owner has said: code that injects synthetic targets, written at this site, is
brought into the repository and run over real scenes that are provided. Some scenes are
a static overhead collection with moving targets and some use rate-tracked pointing. The
targets are much faster than the synthetic sets' and maneuver much less. The
rate-tracked collections come with a record of the line of sight. Stage 3 is then
trained on those scenes.

The spec is planning's to draft and the owner's to approve. What the package's record
says it must settle, in the order the work meets it:

1. **The scene contract.** The injection writes the four files a scene needs and the
   record fields the path reads (`docs/external_scenes.md` sections 3 to 5), with a
   converter from the line-of-sight record to the pointing file (section 4 there, which
   gives the sign convention and a worked example). `scripts/data/check_scene_set.py`
   passes the set before anything else reads it.
2. **The read noise** of the real sensor in counts, which sets the unit of every input
   (section 6.4 there).
3. **The split**, by collection, before injection, with a test set that is read
   once (conventions section 2).
4. **What the injection leaves behind**, and the non-learned baselines scored on the
   injected scenes before any model is tuned (conventions section 2).
5. **The class balance**, measured on the injected training chips with
   `scripts/segmenter/pos_weight.py`. On small synthetic stand-ins with straight
   targets at 3 to 10 px/frame it came out two to four times the value in the shipped
   configs.
6. **The `raw` input configuration first.** It needs the chip and nothing from the front end; its
   training chips are cut with `--no-residuals`. It is scored on every validation
   chip, those of scenes the front end refused included, by running
   `scripts/segmenter/score_chips.py` with a checkpoint and with neither
   `--common-region` nor `--regions`; it then scores over the whole chip
   (`docs/external_scenes.md` section 10). The non-learned baselines cannot score a chip
   without residuals, so on those chips the `raw` model has no baseline beside it.
7. **The early-fusion input configuration (`raw_a3_a1`) where the front end can serve
   it.** A target-following scene, one whose line of sight follows a target, whose
   line of sight travels more than the frame's side less 64 px has no ground every
   frame shares, and the front end refuses it; the checker's `pointing.reach` says
   which scenes those are before anything is run. On a synthetic stand-in at 8 to 10
   px/frame, 64 frames of 512 px, 6 of 8 target-following scenes were refused. Count this
   on the real collections before planning a model around it.

---

## Candidate workstreams

Not opened, no spec. The order is not a recommendation; the owner places them.
`docs/limitations.md` has each in full.

| | Candidate |
|---|-----------|
| C1 | Integrate Stage 3 behind Stage 1 and the classifier. |
| C2 | Retrain the classifier on crops of large scenes; most of the pipeline's missed targets are classifier rejections. |
| C3 | Measure recall per mover; every pipeline number is per connected group. |
| C4 | 1024 x 1024 end to end, never measured. |
| C5 | A next round on the Stage 1 decoder. |
| C7 | Stage 3's weak spots on the synthetic scenes: two cloud layers, faint targets, and the followed target of a target-following scene. |
| C8 | A front end that lines frames up over a moving window of them, for target-following scenes whose frames share no ground. None exists. |

C6, a dataset that a register-and-subtract baseline does not solve, was done before the
package: it is the layered sets of `docs/data.md`.

---

## Standing constraints

Each stands until a spec or the owner lifts it.

- No GPU and no host is used that the owner has not named for the phase.
- The four manifests under `checkpoints/` are not edited. Weights trained here get
  manifests of their own, under new names.
- A shipped config is not edited; copy it to a new name (conventions section 5).
- Do not trim the historical factories from `src/localizer/gate/model.py`.
- A test-set scene is read once, by a model whose weights and threshold are frozen.
- A threshold belongs to the weights it was frozen for. The logit in
  `checkpoints/segmenter_m3_t10_c2_ep135.json` is not carried to weights trained here.

---

## Open items

| | Item | Source |
|---|------|--------|
| O101 | Whether one workstation can reach another is untested. The run tooling does not need it; a run on another workstation is started from a desktop session there, and `run_status.py` on the shared runs root shows it from anywhere. | P101.2 |
| O102 | The run tooling's GPU queries: `docs/runbook.md` says what GPUs they had met when the package was built. Check its reading of each GPU type here on first use. | P101.2 |
| O103 | No part of the package has run on this operating system. | `docs/environment.md` |
| O104 | How many target-following scenes of the real collections the front end refuses. | WS102 item 7 |
| O105 | The trainer takes its validation chips as one index range, and an input configuration that includes a residual needs a residual for every chip in it, so a validation scene the front end refused must fall outside that configuration's range. A list in place of the range is a change under `src/localizer/`. | `docs/external_scenes.md` section 10 |
| O106 | How exact the line-of-sight record is, and whether the collections rotate or change scale over a scene. The front end models translation only. On synthetic stand-ins a drift reaching 16 px or a jitter of 2 px a frame made some target-following scenes fail to align. | `docs/external_scenes.md` sections 4 and 9 |

---

## Datasets

Generated and injected data is never committed. This table says where every copy of a
set is and whether it has been checked against its hash list.

| Dataset | Made by | Where | Notes |
|---------|---------|-------|-------|
| none yet | | | |

The synthetic sets of `docs/data.md` are not on disk here; each regenerates from its
config and seed.

**Splits.** Every set has three parts by scene index: validation (checkpoints,
thresholds, and design choices are selected on it, and no stage reports it as a test
result), training, and test (nothing is tuned or trained on it; a stage reports on it
once, with its weights and threshold frozen). The ranges are in the set's configs and in
this table's notes. Identifiers still call the first `dev` or development and the last
`reserved` (`docs/glossary.md`).

---

## Branches and tags

`main` is the only branch work happens on.

---

## Change log

At most two sentences a row, newest last.

| Date | Change |
|------|--------|
