# Conventions

The operating contract for work on this repository. Every task starts here: the rule
files of the tool in use load by themselves (section 2, "The two tools"), then read this
file, then `Planning/roadmap.md`, then the spec or brief the roadmap's current phase
names. Do not start work before all three have been read. Pull first
(`git pull --ff-only`): another task may have pushed since this working copy was last
used.

This file came with the package the repository was created from. It is the working loop
of the repository that package was cut from, with that site's hosts taken out and this
site's left to be written in (sections 3.3 and 4).

---

## 1. What this project is

A staged learned pipeline that detects small moving targets, one to a few pixels across,
in large overhead video volumes of shape frames x height x width.

| Stage | Package | Role |
|-------|---------|------|
| 1 | `localizer.gate` | The region-proposal model. A CNN + Mamba hybrid scans the whole scene and predicts which 128 x 128 px regions may hold movers. The package also holds the front end: non-learned preprocessing that suppresses background and writes residuals, the input frames minus its prediction of the background. |
| 2 | `localizer.classifier` | Mover or no mover for each 128 x 128 x 64 chip that Stage 1 proposes. |
| 3 | `localizer.segmenter` | Per-voxel mover mask for a chip (volumetric U-Net + 3D Swin), given the chip alone or the chip with the front end's residuals. |

The pages and this file use standard machine-learning terms. Many identifiers and
result files keep older project words (`arm`, `reserved`, `epoch` for a fixed number of
steps); `docs/glossary.md` says what each means.

What each stage is, what it was trained on, what it was measured to do, and what is
known to be wrong with it are in `docs/`. What exists here, what is open, and what is
next are state, and state is in `Planning/roadmap.md` and nowhere else.

Everything in `docs/` was measured before the package was built, on synthetic scenes,
at another site. No number from `docs/` is a result of this repository until a phase
here has reproduced it and a handoff says so.

Comments and config headers in the code cite documents by names such as `spec_0005`,
`handoff_0029`, or `WS6 P6.2f`. Those are the originating repository's and are not here.
`docs/record_index.md` says what each one was and which page of `docs/` carries its
substance. So that the two records are never confused, this repository numbers its
specs, briefs, and handoffs from 1001 and its workstreams from WS101.

---

## 2. Roles and the working loop

| Role | Owns |
|------|------|
| Owner | Approves specs and briefs. Says which GPUs and hosts a phase may use. Writes the site rules (section 3.3). Decides anything that cannot be undone. |
| Planning | Documents in `Planning/`, specs and briefs in `Specs/`, phase exit criteria, review of handoffs, direction changes. Writes no code, no tests, and no handoff. |
| Implementation | Code, tests, configs, handoffs in `Results-Handoffs/`, and the status cells of the roadmap. |

A task, in this file, is one session of a coding tool: it starts with an empty context,
reads the three files, does one piece of work, and ends. A task holds one role. A
planning task is a task in the planning role, and a build task is a task in the
implementation role. The task that built a phase does not review it.

**The two tools.** The package carries rule files for two tools, and both hold the same
two roles.

- *The terminal tool*, which reads `CLAUDE.md` and `.claude/`. Two sessions, one in
  each role, as the originating project ran them. Each role has its own clone of the
  repository, so that neither session stages or commits the other's unfinished files.
  Each clone holds an untracked file `CLAUDE.local.md` of one line, which the tool
  loads beside `CLAUDE.md` when a session starts:
  `This working copy is the planning session's.` or
  `This working copy is the implementation session's.`
  A session that finds neither line asks the owner which role it holds before it writes
  anything. `.claude/rules/` holds the rules the tool loads, `.claude/skills/` the step
  lists a person starts by name (`/start-phase`, `/close-phase`, `/launch-run`, and
  `/check-runs` for implementation; `/plan-brief` and `/review-handoff` for planning),
  and `.claude/agents/` the subagent definitions. A skill is started by a person only:
  each carries `disable-model-invocation: true`, so the tool does not offer it to the
  model. A session that comes to a step a skill holds, such as closing its phase, does
  the step from this file and the files under `.claude/rules/`, and may read the
  skill's file for the order of the steps.
- *Cline in VS Code*, which reads `.clinerules/`. Plan mode holds the planning role and
  Act mode the implementation role. One working copy serves both, so the roles are kept
  apart by task, and a task says which it is in its first line. `.clinerules/` holds
  the rules and `.clinerules/workflows/` the step lists.

Both sets of rule files are digests of this file. Where a rule file and this file
differ, this file wins. A change to a rule is made here first and then in each digest
that carries it. If the site stops using one of the tools, its files are removed in one
commit at the owner's word.

**The loop for one phase (implementation).**

1. `git pull --ff-only`. Read this file, the roadmap, and the spec or brief section the
   current phase names. If a later pull changes any of the three, read it again before
   the next step.
2. Implement on `main` (section 7).
3. Run the test suite of section 6. It must be green.
4. Write the handoff (section 8).
5. Update the roadmap: status, date, commit, and anything found that changes a later
   phase. The detail goes in the handoff; the status cell says where.
6. Commit, push, stop. **One phase per task.** A phase is scoped to fit one task's
   context. A second phase in the same task runs out of context partway and leaves a
   half-built phase with no handoff. The next phase starts in a new task that reads the
   three files from scratch. The roadmap is the only state that crosses tasks, so it
   must be accurate when a task stops.

**Autonomy.** Once the owner has approved a spec or brief, no phase needs a go. A task
takes the current phase and runs it to its handoff without asking, commits and pushes
included. Stop and ask only when one of these happens:

- The spec is wrong or impossible as written and the fix is not cheap.
- A result contradicts a premise or a decision of the spec, so going on would build on
  something already known to be off.
- An exit criterion cannot be met after a reasonable attempt.
- Something unexpected in the environment: a hardware or kernel fault, data loss, a
  credential or network problem, a dataset copy that is not what the roadmap says it is,
  a host that differs from section 4.
- The phase needs something only the owner grants: a GPU or host not named for it, a
  change to a shared environment, data outside the project's folders, a deletion, or
  anything section 3.3 covers.
- The next step cannot be undone or is expensive, and a handoff has just reported an
  anomaly that bears on it.

Everything else, including every open item a spec lists, is a decision to make, record
in the handoff, and move past. An unnecessary stop costs a day. A silent workaround of
a real problem costs a phase.

**Specs are authority.** If building shows a spec decision is wrong and the spec's
version is cheap to build, build it and record the objection with evidence in the
handoff. If it is not cheap, stop and say so before writing the code. Never quietly
build a different decision. Open items in a spec are implementation's choices: pick a
value, put it in `configs/`, and report it.

**Planning.** A planning task drafts a spec or brief from the record, or
reviews a handoff, or records a decision of the owner's. It writes to `Planning/` and
`Specs/` and commits. A draft says it awaits approval until the owner has given it.
A change to this file or the roadmap's rules is planning's to write; a build task
proposes one in its handoff's last section with the evidence.

**Review.** Every handoff is reviewed in a planning task, never by the task that built
the phase, and on a model other than the one that built it where the site offers two.
The review recomputes what the handoff's result files allow,
reads the diff, runs what it can, and writes its finding into the spec or brief as a
dated section and into the roadmap. It reads the rows the exit criteria did not ask
about, since the number that decides the next step is often one nobody thought to
expect anything of.

**What planning checks before it writes.** Each line was paid for by an incident in the
originating project.

- A number in a spec, a roadmap cell, or a message to the owner is read from a handoff
  or a file a handoff names, in this task. Not from memory, not from a summary.
- Before a criterion is called met, its text is read again and the number is confirmed
  to be on the metric the criterion names.
- An exit criterion states the property it guards, not the output a tool is expected to
  print.
- A threshold carried from earlier data is checked against what the metric can reach on
  the data at hand before a criterion uses it.
- A threshold or a micro-averaged number taken over all scenes at once is set by the
  worst scenes. Ask for the per-scene distribution beside it, and split it by whether each upstream step succeeded.
- A claim that an input configuration or a mode does not depend on a step lists the
  scripts between the data on disk and that configuration's output, each one read. The
  originating project wrote that the `raw` input configuration needs no front end
  without reading the training-chip cutter, which read residuals for every
  configuration.
- A wall quoted to the owner comes from a measured rate for the same operation.
- A check that sets a run on one host beside a record from another names its tolerance
  and why. "Equal" is written only for the same code on the same host with
  deterministic settings.
- A check that is the precondition of a step which cannot be undone writes its output
  to a named file before the step.
- A step that writes into a folder is written after reading what this file and the
  tests say about that folder.
- **Before a learned stage is tuned on scenes with injected targets, read what the
  injection leaves in a scene besides a target, and score the non-learned baselines on those
  scenes first** (`scripts/data/score_layered_chips.py`, and `scripts/segmenter/score_chips.py`
  without a checkpoint). The originating project tuned a detector for weeks on
  synthetic scenes that a baseline with no fitted parameter solved, because the renderer
  made the background exactly removable and nobody had read it for that. A model can
  learn to find the injection and not the target.
- **Scenes are split by the real collection they come from, before injection.** Two
  injections into one collection never sit on both sides of a split. The code splits by
  index range, so scenes are numbered by collection (`docs/external_scenes.md`).

**Subagents.** Where the tool offers subagents, a task may use them for independent
modules, a search of the record, or a review pass over its own diff. Only the main task
edits the roadmap, writes the handoff, commits, or pushes; a subagent changes no git
state and edits only the files it was given. The main task checks a subagent's work as
a review checks a handoff: run the tests, read the code, recompute the numbers. A
summary is not a result.

In the terminal tool, every subagent runs at high effort on the model section 4 names
for subagents, whatever model and effort its session was started with. The originating
project kept its subagents on the strongest model it had: the main task can only check
what a subagent hands back, and a weak build or a shallow search costs more to catch
than it saves. How that is held:

- `.claude/agents/` defines the three agent types a session delegates to
  (`general-purpose`, `Explore`, `Plan`) with `effort: high` in their front matter. A
  definition added to that folder carries the same line.
- The package sets no model, so a subagent runs on its session's model until the first
  phase sets one (the roadmap's P101.1). The model is set in one place, the `env` block
  of `.claude/settings.json`: `CLAUDE_CODE_SUBAGENT_MODEL` holds the name the tool lists
  for that model, and `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` holds `"1"`, which puts every
  subagent on it. A name the site does not serve makes every subagent fail to start, so
  the phase that sets it shows a subagent reporting the model.
- Do not pass a model when starting a subagent, and leave `CLAUDE_CODE_EFFORT_LEVEL`
  unset in the shell: it overrides the definitions' effort.
- Definitions load when a session starts. One changed by a pull takes effect in the
  next session.

---

## 3. Repository layout

```
CLAUDE.md              the file the terminal tool loads first into every session
.claude/               the terminal tool's rules/, skills/, agents/, and settings.json
.clinerules/           the rules Cline loads into every task, and workflows/
Planning/
  roadmap.md           state of the project, updated every phase
  conventions.md       this file
Specs/                 spec_NNNN_<topic>.md and brief_NNNN_<topic>.md, from 1001
Results-Handoffs/      handoff_NNNN_<phase>_<topic>.md, from 1001
  figures/             handoff figures (section 8.1)
  data/                the files a handoff's numbers were read from (section 8.2)
src/localizer/
  common/      data loading, blocks, 3D Swin, metrics, plotting, root resolution,
               checkpoint reading
  gate/        the Stage 1 model (model.py, blocks.py, mamba_ref.py, train.py, metrics.py,
               losses.py); the front end (sensor_artifacts.py, terrain_alignment.py,
               scene_predictor.py, front_end_arms.py, pointed_front_end.py,
               residual_dataset.py); the non-learned baselines; track_integration.py
               (track-before-detect)
  classifier/  model, attention, data, trainer
  segmenter/   model.py (VolumetricUNet), chip_data.py, chip_train.py, train.py
  synth/       the generators (swarm.py, layered.py and its parts); no torch, and no
               import from the rest of localizer
  pipeline/    Stage 1 -> classifier evaluation
scripts/       thin command-line wrappers: gate/ classifier/ segmenter/ data/
               pipeline/ run/
configs/       YAML, every tunable
checkpoints/   <name>.json manifests of the weights the documents' numbers were
               measured with. No weight file came with the package.
tests/         pytest suite, mirrors the package; tests/data/ holds small fixtures
docs/          what the package held when it was built, and how to run it
```

### 3.1 Three tiers of document

`Planning/` holds what outranks a spec: the roadmap, this file, decisions that span
workstreams. `Specs/` holds one numbered spec per major component, and briefs for
one-off work that changes no model decision. `Results-Handoffs/` holds what came back
from building. A fact that belongs to more than one spec goes in `Planning/` and the
specs point to it.

A spec or brief carries a status line (drafted, approved and when, each phase's close
and acceptance), its decisions numbered `D1`, `D2`, and so on, its phases with exit
criteria, and the expectations planning wrote before the work, as numbers where it can.
A change after approval is a dated note at the end, not an edit of an approved
decision. Planning's review of each phase is a dated section at the end too.

**The roadmap holds state and stays short.** Every task reads it whole. A status cell
is the date, the commit, one or two sentences of result, and the handoff's name. A
change-log row is at most two sentences. How a thing came to be is in its handoff, its
spec, and git.

**Workstream numbers.** A workstream is one component or one line of work. A new number
is for a new component. Work that carries a finished workstream to new data, or alters
it, reopens it with further phases numbered on from its last. A phase added by a note
takes a letter (`P102.1a`). Handoffs are named by workstream and phase.

### 3.2 Package dependency rule

Asserted by `tests/test_layering.py`: `pipeline -> {gate, classifier, common}`,
`gate -> common`, `classifier -> common`, `segmenter -> common`, `synth` isolated,
`common` imports nothing else, and no `__init__.py` imports anything. The generator has
no torch dependency. The Stage 3 path (the front end, the chip loader, trainer, and
scorer) loads no compiled Mamba kernel, and `tests/segmenter/test_stage3_without_kernels.py`
holds that.

### 3.3 Site rules

This section is the owner's and is empty in the package. It says what may be written
into a tracked file about this site: its hosts, its paths, its collections, and
properties of the real data.

Until the owner has written it, a task that is about to put any of those into a tracked
file, a commit message, or a handoff stops and asks first. That is one of the stops of
section 2.

---

## 4. Environment

The package was built and measured on one x86-64 Linux workstation and on aarch64
GB10 training nodes. Nothing in it has run at this site. `docs/environment.md` says
what each tier needs and what has not been tried.

**The first build task fills this table with the owner** and commits it, within section
3.3. Until a row is filled, a task that needs it stops and asks.

| | |
|---|---|
| Workstations and their GPUs | to be filled |
| The shared filesystem's mount, and what lives on it | to be filled |
| The git server's remote | to be filled |
| The data root, the runs root, the checkpoints root | to be filled |
| The conda envs, and how each was built | to be filled |
| Whether one workstation can reach another, and how | not tested; to be filled |
| Who else uses these GPUs, and how a task tells | to be filled |
| The coding tool in use, its version, and the version of the terminal tool it runs | to be filled |
| The model names the tool lists, and the model each role's session is started on | to be filled |
| The model subagents run on (section 2), as set in `.claude/settings.json` | to be filled |
| Where the planning clone and the implementation clone are | to be filled |

### 4.1 Locations and paths

- **Git is the source of truth** for code, configs, specs, handoffs, and this file.
  Edits and commits come from one working copy at a time. A run on another workstation
  pulls before it starts and records its commit (section 4.3).
- **The three roots.** Scripts resolve relative names against `--data-root`,
  `--runs-root`, and `--checkpoints-root`, which default to `LSL_DATA_ROOT`,
  `LSL_RUNS_ROOT`, and `LSL_CKPT_ROOT`. Configs name things relatively; no tracked file
  holds an absolute path.
- **Run output goes under the runs root**, never next to the source and never under a
  home directory. With the runs root on the shared filesystem, every workstation's runs
  are visible from any one of them (`scripts/run/run_status.py`).
- **Generated data, weights, and run folders are never committed.** Each dataset on
  disk carries a hash list, and the roadmap's dataset table says where every copy is
  and whether it has been checked against that list.

### 4.2 GPUs

- **One GPU a run, by explicit choice.** A job is started with
  `scripts/run/launch_run.py --gpu <index or UUID>`, which exports the choice and
  refuses a GPU that already has a compute process. On a workstation with several
  GPUs, each run names its own.
- **A GPU with someone else's process on it is left alone.** Use only the hosts and
  GPUs the owner has named for the phase.
- **Which tier.** The Stage 3 path needs Tier 0 with a CUDA build of torch and nothing
  compiled. Stage 1 training needs the compiled Mamba kernels of Tier 1
  (`docs/environment.md`).
- **Training is not bit-reproducible across hosts or GPU types.** A handoff that
  reports a trained model names its seed, host, GPU, and env. A verdict that rests on
  one run from one seed says so. A comparison between two GPU types states its tolerance before the
  run, not after.

### 4.3 Long jobs

A job that runs for hours is treated as failed until it proves otherwise.

- **Smoke first.** Run the exact command on a tiny input on the same host, read its
  rate, then launch the full job. Measure the rate at the worker count the job will run
  with.
- **State the expected wall** from the measured rate before launching
  (`launch_run.py --wall-h`). A job past 1.5 times it is failed until shown otherwise.
  The watcher checks that, not a person.
- **Progress at least every five minutes.** A job silent for twenty minutes with an
  idle GPU is stalled: capture its log, kill it, resume.
- **Checkpoint anything that runs over an hour.** No job holds the only copy of its
  results in memory.
- **Detached means detached.** A job must outlive the terminal and the remote desktop
  session that started it. `launch_run.py` starts it in its own session with all three
  descriptors redirected, writes a pidfile first, and refuses to start while that
  pidfile names a live job. Never edit a script a running job is using. Kill by the
  pidfile, and kill the whole process group: data-loader workers outlive their parent.
- **A run records what it ran.** The launcher writes `job_record.json` before the job
  starts: the commit and `git status --porcelain`, the host, the GPU's name and memory,
  the env's name with the sha256 of its `pip freeze`, and the config as resolved.
- **Chains stop on the first failure.** A `DONE` marker is written only with the output
  file present, and a close-out reads the output files, never the markers.
- **Every wait has a bound and a sentinel.** A polling loop has a maximum count and
  waits on a file or log line that means completion, not on a log file existing.
- **A test of a launcher cannot reach a real run.** It takes its run folder as an
  argument with no default.
- **Capture the training log before killing anything.** Mid-run state is in the log
  alone until the run closes.
- **A reported metric is measured on saved weights**, and the checkpoint-selection
  rule matches the metric reported. The originating project carried a Dice of
  0.90 for six months for weights that were never saved; the saved ones scored 0.39.
- Before leaving a job to run, answer: if it crashed or stalled now, would anyone know
  within thirty minutes?

### 4.4 Commands

```bash
pip install -e ".[dev]"                          # in the env; docs/environment.md has the tiers
CUDA_VISIBLE_DEVICES="" pytest tests/            # CPU suite (CUDA and Mamba tests skip)
python scripts/data/check_scene_set.py --data-dir <set> --json-out <file>
python scripts/data/write_front_end_residuals.py --data-dir <set> ... --allow-refusals
python scripts/data/cut_training_chips.py cut --config <yaml> ... --no-residuals   # the raw arm's chips
python scripts/segmenter/pos_weight.py --indices <lo-hi> --chips <set> --no-residuals --out <json>
python scripts/run/launch_run.py --run-dir <runs_root>/<run> --gpu 0 --wall-h <h> \
    --expect <output file> --watch -- python scripts/segmenter/train_chips.py --config <yaml>
python scripts/run/run_status.py --runs-root <runs_root>
```

`docs/runbook.md` has each step with the lines to expect, `docs/external_scenes.md`
what a provided scene set must hold, and `scripts/run/README.md` the run tooling.

---

## 5. Code standards

They bind code written or touched here. Existing code is brought up to them when a
phase touches it, not in a rewrite of its own.

**Language and libraries.** Python >= 3.10. NumPy is the default and is vectorized; no
Python loop over voxels or frames.

**Type annotations** on every public function and method.

**Docstrings on every class, method, and function.** A docstring says what the code
does and why it exists: what breaks or becomes wrong without it. It lists every input
and return with type, shape with the axis order named (for example `(B, C, T, H, W)`),
units, and default. It does not restate a type the signature already gives.

**Comments** explain the algorithm and the math in the terms of the problem: movers,
volumes, chips, residuals, losses. When a line encodes a relation, name it.

**Units and axes.** State them everywhere. Sizes in pixels, time in frames, speeds in
pixels per frame, memory in GiB, wall time in seconds or hours.

**No magic numbers.** Config is a dataclass loaded from YAML. Anything a reviewer could
argue about is in `configs/*.yaml` with a comment on why that value. A shipped config
is not edited: copy it to a new name and change the copy, so the documents' numbers
keep the configs they were measured with.

**Determinism.** Every random draw in a generator comes from a seeded
`numpy.random.Generator`, per scene. Never touch the global `numpy.random` state. The
same seed and config give byte-identical output on one host, and a test proves it. The
scripts of the front end set the BLAS thread count to one before NumPy is imported;
keep that order, since a different count changes the last bits of the A3 residual.

**Fail loud.** Validate at module boundaries. When you raise, name the offending value
and what was expected. Silent clamping of a bad input makes bugs.

**Clean code.** No emojis or non-ASCII decoration in code. No reference to an AI
assistant in code, comments, or the documents under `docs/`.

---

## 6. Testing

Code is not delivered until it is tested. The suite is in `tests/`, mirrors the package,
runs under pytest, and runs on small volumes.

- **Unit.** Every public function. Test the math, not only that the code runs.
- **Invariant.** Output shapes for every supported input shape. The layering rule. A
  mask and its volume stay aligned through every crop.
- **Regression.** Frozen fixtures with committed expected output, small enough for the
  repository, and the checkpoint manifests. When output legitimately changes, the
  fixture update is its own commit with the reason.
- **Determinism.** Same seed and config twice gives byte-identical generator output.
- **Edge cases.** No movers, one mover, a mover on the scene border, a chip at the
  scene corner, movers that cross, a batch of one.

Every numerical assertion states a tolerance, and a comment says where it came from. No
existing test is edited to make a change pass: a change that alters default output is
shown by a before-and-after run on one host, and the handoff lists every file that
differs and why.

**Which suite, where.** The CPU suite must be green before every handoff. Tests marked
`gpu` need CUDA; they run on a GPU the owner has named, in any phase that changed code
under `src/localizer/` other than `synth`, and the handoff names the host and env. A
test does not depend on how many CPUs the host has. A resume or checkpoint test stated
on the CPU has a `gpu`-marked counterpart test that resumes on CUDA.

The handoff records test counts, runtime, and any skips with the reason.

---

## 7. Git

- All work goes on `main`. A branch needs a reason, said in the roadmap before it is
  made.
- Pull before starting and again before pushing (`git pull --ff-only`). Planning's
  commits touch `Planning/` and `Specs/`; a build task's touch everything else and the
  roadmap's status cells.
- Stage by naming paths (`git add <path>`), not with `git add -A` or `git commit -a`,
  so that a commit holds what its task wrote and nothing another task left in the
  working copy. The one exception is the restore of the roadmap's P101.1, which is
  committed whole.
- Commit subject in the imperative, under 72 characters. The body explains why.
- Commits are made under the owner's name and email. Commit messages carry no reference
  to an AI assistant or its maker, and no co-author or "generated with" trailer.
- Never commit: datasets, generated volumes, weights (`.pt`, `.pth`, `.safetensors`),
  run folders, logs, wheels, credentials, tokens, `.env` files. The exceptions are the
  small `.npy` fixtures under `tests/data/`, handoff figures, and a handoff's result
  files, within the limits of sections 8.1 and 8.2.
- After a commit, list what is still uncommitted in the working tree, untracked files
  included, and either commit it, ignore it on purpose, or name it in the handoff. A
  handoff that cites a script the repository does not hold is a broken handoff.

---

## 8. Handoffs

One Markdown file per phase in `Results-Handoffs/`, named
`handoff_NNNN_<phase>_<topic>.md`. A handoff for a brief outside a workstream is
`handoff_brief_NNNN_<topic>.md`. Structure:

1. Header table: phase, spec and section, date, commit, environment (host, GPU, env,
   and for a trained model the seed).
2. What was built, in a few paragraphs.
3. How to run it, with exact commands.
4. Test results: counts, runtime, skips.
5. Exit criteria, each restated with the number that satisfies it. If one is not met,
   say so plainly and say what it would take. A criterion stated on a metric has its
   table or figure beside it (section 8.1).
6. Choices made against the spec's open items, and the config keys that hold them.
7. Deviations from the spec, with reasons.
8. Known limitations.
9. What the next phase needs to know, proposals for `Planning/` included.

**Numbers.** Every number in a handoff is read from a file the task opened, and the
handoff names the file. A number is never carried in from a summary or an earlier
draft. When several runs fail, name each run's failure on its own terms:
predict-everywhere and predict-nothing are different failures. A high score is reported
with the mechanism that earned it and one metric a degenerate route would not satisfy.
A component is judged on the system's output where a system measurement exists.

A handoff reports results. It does not narrate deciding.

**A state file.** A phase whose work spans more than one task writes
`Results-Handoffs/session_NNNN_<phase>_state.md` at each hand-over: where every job
stands with its host and stated wall, what is queued and the precondition it waits on,
the open items, what is not committed. The next task reads it after the roadmap. The
handoff supersedes it at the close.

### 8.1 Figures and tables

**A result that can be read from metrics is shown, not only stated.** When a phase's
outcome is carried by metrics (a training run, a scoring pass, a comparison of models or
baselines, a timing), its handoff holds:

- a table for every set of numbers that is compared, one row per model, run, or baseline
  and one column per metric, each column named as section 9 asks;
- a plot wherever the shape carries the result: training and validation loss, the
  checkpoint-selection metric, and the learning rate against optimizer steps, with the
  selected checkpoint annotated; a metric against the decision threshold, as an FROC,
  precision-recall, or ROC curve; the distribution of a per-chip or per-scene value
  beside any micro-averaged number; the runs of a comparison on common axes.

Each is drawn from the handoff's committed result files (section 8.2), a plot by a
script the repository holds, with the axes' quantities and units, the split, and the
checkpoint named. Nothing is scored again to draw one. A phase with no metric outcome
owes none. A review does not accept a metric result given in prose alone.

A figure is embedded in the handoff where its result is discussed, with a one-line
caption saying what it shows and what to look at. Files go in
`Results-Handoffs/figures/`, named for the handoff. Under about 2 MB a PNG and 20 MB a
phase; git history is permanent. No arrays, no video.

### 8.2 Result files

The files a handoff's numbers were read from are committed with it, unchanged, under
`Results-Handoffs/data/<handoff name without .md>/`, so a review can recompute them
from the repository. Text only: JSON, CSV, Markdown. About 1 MB a file and 5 MB a
phase; a larger file stays under the runs root and the handoff says so. No logs, no
arrays, no run folders. Section 3.3 governs what such a file may hold about real data.

---

## 9. Writing standards

For code comments, docstrings, the roadmap, specs, handoffs, and any other prose in the
repository.

- ASCII only. No emojis, smart quotes, long dashes, arrows, superscripts, or Greek
  letters. Write `->`, `+/-`, `>=`, `512x512`, and spell out `sigma`.
- Plain, direct, active voice. Paragraphs by default; bullets when the content is a
  list.
- Say the number, and say what it counts. "Recall 0.898 over counted visible
  target-frames at 0.94 false positives per 16 chip-frames" beats "strong
  performance".
- **Standard machine-learning terminology**, in every reply of a task and every file it
  writes, with nothing that clashes with it. A term with an established meaning keeps
  it: an epoch is one pass over the training set; validation data is what checkpoints
  and thresholds are selected on; test or held-out data is touched by no training and
  no selection. A concept that has a standard name is called by it: precision, recall,
  false positives per frame, micro and macro average, baseline, ensemble, warm restart,
  checkpoint selection. A metric is named with what it is computed over, how it is
  averaged, the threshold, and the split. A name the project coins is defined in
  standard terms at first use and is never a word that already means something else in
  the field.
- **Identifiers keep the words they have**: file, package, config-key, flag, run,
  checkpoint, and dataset names, and the keys and columns of result files. Some carry
  older project words (`epoch_chips`, `--reserved-range`, `arm_channels`, `ep135`).
  `docs/glossary.md` says what each means, and text that leans on one gives the
  standard term and puts the identifier's word beside it once. In the Stage 3 chip
  trainer an `epoch` under `train_order: permutation_stream` is an interval of
  `epoch_chips` chips, 225 optimizer steps in the shipped configs, and not a pass over
  the training set; training lengths there are stated in optimizer steps.
- Claim what was tested. "Not productive for values in [8, 93]" is a result;
  "falsified" is a claim about every value nobody ran.
- Banned: "honest", "bites", "free lunch", "this is exactly where", "this is precisely
  why", and "X is where Y lives". Avoid "delve", "leverage" as a verb, and "robust" as
  filler.
- After a framing changes in a document, search the whole document for the old framing.
- The reader is an engineer or researcher in small-target detection in overhead video,
  smart and busy. Explain the reasoning, skip the ceremony.

---

## 10. Definition of done for a phase

1. The exit criteria are met and shown with numbers.
2. The suite of section 6 is green, counts recorded.
3. Docstrings and comments meet section 5.
4. Every tunable is in `configs/`.
5. The handoff is written per section 8, with the tables and plots of section 8.1 where
   the outcome is carried by metrics, and in the terminology of section 9.
6. The roadmap is updated.
7. `main` is pushed and the working tree holds nothing uncommitted that the handoff
   does not name.
8. Every long job of the phase ran under a stated wall and a progress signal; the
   handoff lists any that ran past its wall or was relaunched, with the cause.
9. Nothing the phase committed breaks section 3.3.
