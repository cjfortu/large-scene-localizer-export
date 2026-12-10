# Runbook

> **This package ships no trained weights.** `checkpoints/` holds only the four
> `<name>.json` manifests. Day one, in order: restore the names and install (step 1),
> set the locations (step 2), run the tests (step 4), then the [Stage 3](glossary.md) path (steps S1
> to S10): the synthetic smoke test first (S1; a smoke test runs the real commands on a tiny input),
> then a provided scene set (S2 to S9). Stage 1, the region-proposal model (the record's "gate"), and
> the classifier keep their steps (5 to 9) after Stage 3's. Step 3 and the
> evaluation steps need weight files: your own, or the original ones if they arrive
> separately.

**What this is.** Copy-pasteable steps from a fresh checkout to every run the package
supports, each with the lines to expect. Commands are bash unless marked PowerShell, and
run from the repository root.

**State.** Stage 1 and Stage 2 (the classifier) are measured end to end on
synthetic 512x512 swarm scenes. Stage 3 is the segmenter `segmenter_m3_t10_c2_ep135`, the checkpoint saved after interval 135
(an interval of 225 optimizer steps; 30 375 steps) of its run
(`checkpoints/segmenter_m3_t10_c2_ep135.json`, which also holds the threshold frozen for
those weights), a `VolumetricUNet` given a 128x128x64 [chip](glossary.md) (a crop of a scene) and the
[front end](glossary.md)'s A1 and A3 [residuals](glossary.md) with their valid masks, trained on synthetic layered chips. It is not
integrated behind Stage 1 and the classifier (`docs/limitations.md`, C1). The Stage 3
path needs Tier 0 with a CUDA build of torch and no compiled extension; Stage 1's
training needs Tier 1 (`docs/environment.md`).

Expected lines that come from a run name the file they were read from. Where a run of
this page gives other numbers on another host (losses, walls), the criterion the step
states is what to check, not equality.

## 1. Install

### Restoring the transferred tree (first, before any other command)

The transferred snapshot has `.txt` appended to every script and executable-type file
(`TRANSFER_RENAMES.txt` lists the pairs). Restore the names first; the script verifies
`MANIFEST.transfer.sha256`, renames back without overwriting anything, verifies
`MANIFEST.sha256`, and prints `PASS` or `FAIL` (`README.md` has the decode step that
comes before it). Skip this if the names already end in `.py`.

```bash
cp restore_names.sh.txt restore_names.sh && sh restore_names.sh   # Linux; expect: PASS: ...
```

```powershell
Copy-Item restore_names.ps1.txt restore_names.ps1                  # Windows
powershell -NoProfile -ExecutionPolicy Bypass -File .\restore_names.ps1   # expect: PASS: ...
```

### Install the environment

Tier 0 (any OS, CPU; details and Windows and conda variants in `docs/environment.md`):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements/base.txt
python -m pip install -e . --no-deps
```

Tier 0 on GPU (Windows or Linux with an NVIDIA GPU, nothing compiled; what Stage 3
needs): Tier 0 as above, then

```bash
python -m pip install torch==2.12.0+cu130 --extra-index-url https://download.pytorch.org/whl/cu130
```

Tier 1 from source (Linux x86-64 or WSL2, NVIDIA GPU, CUDA 13.0 toolkit with nvcc;
prerequisites, build time and gotchas in `docs/environment.md`, "Tier 1 from source";
the fused kernels do not build on Windows). Only Stage 1 needs it:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements/cuda-linux-x86_64-build.txt
MAMBA_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=4 NVCC_THREADS=2 \
  python -m pip install --no-build-isolation -r requirements/cuda-linux-x86_64.txt
python -m pip install -e . --no-deps
```

Or build the same thing as a Docker image: `docker build -t large-scene-localizer:tier1 .`

If the fused kernels fail to import, Stage 1 silently runs the slow reference Mamba, so
check the backend before timing or training Stage 1 (`reference` on Tier 0, CPU or GPU;
`mamba_ssm` on Tier 1):

```bash
python -c "import localizer.gate.blocks as b; print(b.MAMBA_BACKEND)"
```

## 2. Set the three locations

```bash
export LSL_DATA_ROOT=$PWD/work/data      # datasets: <root>/<dataset>/...
export LSL_RUNS_ROOT=$PWD/work/runs      # training and evaluation output
export LSL_CKPT_ROOT=$PWD/checkpoints    # weight files next to their manifests (none ship; step 3)
mkdir -p "$LSL_DATA_ROOT" "$LSL_RUNS_ROOT"
```

PowerShell:

```powershell
$env:LSL_DATA_ROOT = "$PWD\work\data"
$env:LSL_RUNS_ROOT = "$PWD\work\runs"
$env:LSL_CKPT_ROOT = "$PWD\checkpoints"
New-Item -ItemType Directory -Force $env:LSL_DATA_ROOT, $env:LSL_RUNS_ROOT
```

Most scripts also take `--data-root`, `--runs-root` or `--checkpoints-root` in place of
the variables; each script's `--help` says which. Keep run output and data off the
repository tree.

## 3. Verify the checkpoints (only if the weight files arrived separately)

No weight files ship with this package; on a fresh tree this check prints
`MISMATCH MISSING` for each of the four files, which is expected. If the original
weights arrive separately, put the `<name>.safetensors` files in `$LSL_CKPT_ROOT` under
the names in the manifests and run the check: it must print `OK` for each. The weight
files are `state_dict`s in safetensors format, with no metadata; `safetensors_sha256` in
the manifest is their identity.

```bash
python - <<'EOF'
import hashlib, json, os, pathlib
root = pathlib.Path(os.environ["LSL_CKPT_ROOT"])
for m in sorted(pathlib.Path("checkpoints").glob("*.json")):
    man = json.loads(m.read_text())
    f = root / (man["name"] + ".safetensors")
    h = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "MISSING"
    print(f"{f.name:45s} {'OK' if h == man['safetensors_sha256'] else 'MISMATCH ' + h}")
EOF
```

## 4. Run the tests

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -q      # the CPU suite
python -m pytest tests/ -q -m gpu                       # the gpu-marked tests, on a GPU with Tier 1
```

`README.md` states the counts measured on the package. On a CPU run the CUDA and Mamba
tests skip; a test that needs a weight file skips without it. Two 1024x1024 shape tests
run only with `LOCALIZER_RUN_1024_TESTS=1` and need more than 24 GB of GPU memory.

## Stage 3

Steps S1 to S10 take scenes from a folder on disk to a trained and scored Stage 3 model.
`docs/external_scenes.md` is the contract a scene set must meet, with what each step
reads; `docs/segmenter.md` has the model, the input configurations, and how the checkpoint is
selected and a threshold set. The steps were run end to end, on the development workstation's CPU, over synthetic
stand-in sets of 16 scenes; the expected lines below are from the end-to-end run on the fast
stand-in (512x512x64, straight [targets](glossary.md) at 8 to 10 px/frame), on which the front end
refuses most target-following scenes, so that every branch of the path shows. Its files are
under `docs/results_data/external_scenes/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/`
(below, `<fast>/`) and
`docs/results_data/external_scenes/handoff_0037_ws7-p7-2_documents-and-kit/note2_item1_raw_on_refused_scenes/`
(below, `<item1>/`).

### S1. The Stage 3 smoke on synthetic scenes

Make a stand-in with the layered generator and run it end to end through every step of S2 to S9
with one command. The end-to-end run gives every step its own data and runs roots under
`--out-dir`, so nothing reaches a real set; it stops at the first failure and writes one
JSON line a step to `<out>/walk.jsonl`.

```bash
S=$LSL_RUNS_ROOT/stand_in        # scratch for the smoke; not the repository tree
python scripts/data/make_stand_in_scenes.py --config configs/data/stand_in_512x512x64_fast.yaml \
    --variants configs/data/stand_in_variants.yaml \
    --out-dir $S/stand_in_512x512x64_fast --run-dir $S/make_512x512x64_fast --workers 8
python scripts/data/check_scene_set.py --data-dir $S/stand_in_512x512x64_fast \
    --chip-config configs/data/stand_in_chips.yaml
python scripts/data/walk_stand_in.py --scene-dir $S/stand_in_512x512x64_fast \
    --out-dir $S/walk_512x512x64_fast --workers 8
```

Expect:

- `make_stand_in_scenes.py`: 16 scenes, 8 target-following and 8 not, 12 target-present and 4 target-absent,
  target speeds 8.0 to 10.0 px/frame (`counts` and `speed_px_per_frame` in
  `<run-dir>/stand_in_summary.json`; on record, `<fast>/make_512x512x64_fast/stand_in_summary.json`
  read 8.0017 to 9.9949).
- the checker: `checked 16 scenes: 6 failed, 0 with warnings only, 10 clean; set: 0
  failures, 0 warnings; wall 7.4 s; exit 1` (`<fast>/checker/512x512x64_fast.txt`). The
  six failures are `FAIL [pointing.reach ...]`, target-following scenes whose frames share too
  little ground (`docs/external_scenes.md` section 6.6). Here that is expected; on a set
  with no fast followed target (the target the line of sight follows; `configs/data/stand_in_512x512x64.yaml`) every scene is
  clean and the exit is 0.
- the end-to-end run: every line of `walk.jsonl` with `"ok": true`, in this order: `configs`,
  `front_end`, `refusals`, `cut_scene_chips`, `cut_residual_chips`,
  `check_residual_chips`, `cut_training_chips_raw`, `cut_training_chips`, `kept_scenes`,
  `pos_weight_raw`, `pos_weight_raw_a3_a1`, `probe_raw`, `stated_wall_raw`, `train_raw`,
  `losses_raw`, the same four for `raw_a3_a1`, `score_references`, `score_raw`,
  `score_raw_a3_a1`, `summarize`, `score_raw_every_dev_chip`,
  `summarize_raw_every_dev_chip`, `chip_contents`. Each step's own lines are under S2 to
  S9. On the development workstation's CPU, 8 cores, the end-to-end run's steps took 241 s in all
  (the sum of `wall_seconds` in its `walk.jsonl`, which holds absolute paths and is in
  the originating project only).

`--device cuda` hands the GPU to the trainer and the scorer. To run the smoke on a GPU
as a detached job, launch the end-to-end run with the run tooling (section R):

```bash
python scripts/run/launch_run.py --run-dir $S/walk_gpu_job --gpu 0 --wall-h 0.5 \
    --expect $S/walk_512x512x64_fast_gpu/walk.jsonl -- \
    python scripts/data/walk_stand_in.py --scene-dir $S/stand_in_512x512x64_fast \
    --out-dir $S/walk_512x512x64_fast_gpu --workers 8 --device cuda
```

On a GPU, each input configuration's `runs/probe_<arm>/probe_result.json` holds `seconds_per_step_mean`
and `peak_memory_gib`, and the training-log entries of the two-interval runs hold
`peak_memory_gib` too. At this package's validation the end-to-end runs ran on a CPU, 8 cores of
an x86-64 workstation, every step `ok`
(`docs/results_data/environment/handoff_0048_ws7-p7-3b_build-and-validation/walks.json`;
the previous build's in
`docs/results_data/environment/handoff_0043_ws7-p7-3a_rebuild-and-validation/walks.json`,
with the same refused scenes, training chips and `pos_weight`),
and a separate Stage 3 smoke of the five-channel early-fusion input configuration at batch 8 ran on that workstation's
GPU (`docs/environment.md`, "GPU memory: what fits where"). The end-to-end run itself has not been
tried with `--device cuda`.

### S2. Check the provided scene set

```bash
python scripts/data/check_scene_set.py --data-dir $LSL_DATA_ROOT/<set> [--frames T --size H W] \
    [--chip-config <yaml>] [--read-noise-counts <counts>] --json-out $LSL_RUNS_ROOT/<run>/check.json
```

Expect one line per finding, `<stem> <FAIL|WARN> [<item>: <contract words>] <message>`,
then a summary line of the form above, and exit 0 only when nothing fails. Fix every
`FAIL` before any later step except `pointing.reach`, which marks a target-following scene the
front end will refuse (S3). On scenes 0 to 99 of the synthetic `layered_v2_512x512x64`
it read `checked 100 scenes: 0 failed, 0 with warnings only, 100 clean; set: 0 failures,
0 warnings; wall 4.7 s; exit 0`
(`docs/results_data/external_scenes/handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/checker_real/layered_v2_512x512x64_0-99.txt`).

### S3. Front-end residuals, refused scenes allowed

```bash
C=$(git rev-parse HEAD)          # or the package's commit from PROVENANCE.md
python scripts/data/write_front_end_residuals.py --data-dir $LSL_DATA_ROOT/<set> --indices 0-N \
    --residual-out $LSL_DATA_ROOT/<set>_residual --residual-commit $C --frozen-commit $C \
    --workers 8 --log $LSL_RUNS_ROOT/<run>/front_end.jsonl --allow-refusals
```

Expect `N scenes, 0 already written, N to write on 8 workers`, a progress line
`n/N, wall .. s, eta .. s`, and for each refused scene a warning
`scene <i> (vid<i>_<label>) refused by the front end, no residuals written: <reason>`;
at the end, `the front end refused <k> of <N> scenes, which have no residuals: <list>`.
Without `--allow-refusals` a refusal makes the exit 1; any other error stops the writer.
`front_end.jsonl` holds one line a scene: `alignment_error_px` for a written scene,
`"refused": true` with the reason for a refused one. On the fast stand-in's scenes 0 to
11 it refused 0, 2, 7, 9 and 11, the line for scene 2 reading `the ground every frame
shares after the pointing path is 142 x 33 px, under one 64 px seed tile of the terrain
alignment; the path travels 370 x 479 px (rows x cols, whole px) over a 512 x 512 frame`
(`<fast>/walk_512x512x64_fast/front_end.jsonl`).

### S4. Cut the chips that are scored

One chip per scene for validation and scoring, then its residual chips:

```bash
python scripts/data/cut_layered_chips.py --config <chip yaml> --source-dir $LSL_DATA_ROOT/<set> \
    --out-dir $LSL_DATA_ROOT/<chip set> --start 0 --stop <n dev> --workers 8 --run-dir $LSL_RUNS_ROOT/<run>/cut_scene_chips
python scripts/data/cut_residual_chips.py --scenes $LSL_DATA_ROOT/<set>_residual \
    --chips $LSL_DATA_ROOT/<chip set> --out $LSL_DATA_ROOT/<residual chip set> --indices 0-<n dev - 1> \
    --commit $C --workers 8 --log $LSL_RUNS_ROOT/<run>/residual_chips.jsonl
python scripts/data/cut_residual_chips.py --check --scenes $LSL_DATA_ROOT/<set>_residual \
    --chips $LSL_DATA_ROOT/<chip set> --out $LSL_DATA_ROOT/<residual chip set> --indices 0-<n dev - 1> \
    --workers 8 --report $LSL_RUNS_ROOT/<run>/residual_chip_check.json
```

`<chip yaml>` is a copy of `configs/data/layered_128_v2.yaml` (or
`configs/data/stand_in_chips.yaml`) with the set's own dataset names. The cut ends with
`<m> chips cut, <k> left out for want of a residual record: <list>`; on the fast
stand-in's four validation chips, 2 cut and chips 0 and 2 left out, the two refused in
S3. The check ends with
`all_equal True; ...` and exits 0; it fails when a left-out chip has residual files or
when every chip is left out (a wrong folder).

### S5. Cut the training chips: the `raw` input configuration without residuals

The `raw` input configuration reads the chip alone, so its training chips are cut with
`--no-residuals` from every training scene, refused ones included. An early-fusion input configuration's
training chips are cut with the residual set and leave out each refused scene:

```bash
python scripts/data/cut_training_chips.py smoke --config <train chip yaml for raw> --indices <train range> \
    --scene-dir $LSL_DATA_ROOT/<set> --no-residuals --stage $LSL_DATA_ROOT \
    --state-dir $LSL_RUNS_ROOT/<run>/state_raw --commit $C --workers 8
python scripts/data/cut_training_chips.py smoke --config <train chip yaml> --indices <train range> \
    --scene-dir $LSL_DATA_ROOT/<set> --residual-dir $LSL_DATA_ROOT/<set>_residual --stage $LSL_DATA_ROOT \
    --state-dir $LSL_RUNS_ROOT/<run>/state --commit $C --workers 8
```

`<train chip yaml>` is a copy of `configs/data/layered_v2_train_128.yaml` (or
`configs/data/stand_in_train_chips.yaml`) with the set's names, `source_datasets`,
excluded ranges, and Block A and Block B; the `raw` copy names a chip set of its own. `smoke` cuts,
checks and lists the chips of the given scenes in one call; a set cut in index ranges uses the
subcommands `cut`, `check`, `block-files`, `promote-record` and `close`, each with the
same `--no-residuals` (`docs/external_scenes.md` section 1). Each ends with
`smoke: <chips> chips from <scenes> scenes, cut .. s, check .. s, lists .. s, all_ok True;
residuals <True|False>; <k> scenes left out for want of a residual record: <list>`.
On the fast stand-in's 8 training scenes: 92 chips for `raw` with none left out, 74 for
the five-channel early-fusion input configuration with scenes 7, 9 and 11 left out (`every_voxel.chips` in
`<fast>/walk_512x512x64_fast/pos_weight_raw.json` and `pos_weight_raw_a3_a1.json`).

### S6. Measure the class balance

```bash
python scripts/segmenter/pos_weight.py --indices 0-<chips - 1> --chips <raw train chip set> --no-residuals \
    --configs <raw arm yaml> --out $LSL_RUNS_ROOT/<run>/pos_weight_raw.json
python scripts/segmenter/pos_weight.py --indices 0-<chips - 1> --chips <train chip set> \
    --residuals <train residual chip set> --configs <multi-input arm yaml> --out $LSL_RUNS_ROOT/<run>/pos_weight_raw_a3_a1.json
```

`<raw arm yaml>` is a copy of `configs/segmenter/chips_raw.yaml` (or
`configs/segmenter/stand_in_raw.yaml`) under a new name, with the set's chip set names,
`train_index_file` or `train_indices`, `dev_indices`, and the sensor's
`read_noise_counts`; the script writes the measured `pos_weight` into it. Never edit a
shipped config in place. Expect `wrote pos_weight <value> into <yaml>` and
`pos_weight = <value> (<truth> truth of <voxels> voxels); wrote <out>`. On the fast
stand-in: `pos_weight = 2683.018474 (35942 truth of 96468992 voxels)` for `raw` and
2712.383362 (28597 truth of 77594624 voxels) for the early-fusion input configuration (`every_voxel` in
the two files of S5). The value belongs to the chips it was measured on; the shipped
configs' 641.146 belongs to the synthetic training set.

### S7. A two-interval smoke, then the run

A diagnostic run first (a few steps and a validation pass), then the two-interval smoke with the
same config and `num_epochs: 2`, then the full run with its wall stated from the
smoke's rate (section R). `num_epochs` counts the trainer's intervals: under
`train_order: permutation_stream` an interval is `epoch_chips` chips (in the stand-in configs
8 chips at batch 2, 4 optimizer steps; in the shipped model's config an interval of 225
optimizer steps), and under the default `train_order: shuffle`, as in
`configs/segmenter/chips_raw.yaml`, an interval is one epoch, a pass over the training set:

```bash
python scripts/segmenter/train_chips.py --config <raw arm yaml> --output-root $LSL_RUNS_ROOT/<run>/probe_raw \
    --probe-steps 2 --probe-dev-pass
python scripts/segmenter/train_chips.py --config <raw arm yaml> --output-root $LSL_RUNS_ROOT/<run>/smoke_raw \
    --num-epochs 2
```

The diagnostic run writes `probe_result.json` with `all_finite: true`, `seconds_per_step_mean`,
and on a GPU `peak_memory_gib`. Each interval logs
`[epoch <n>] train: loss=<..> micro_p=<..> ... lr=<..>`, `[epoch <n>] dev: loss=<..> ...`
and `[epoch <n>] wall train=<..>s dev=<..>s`, and writes `models/ep<nnn>.pth` and a line
of `history.jsonl`. On the fast stand-in, `raw`, train / validation loss: interval 1
1.3075145 / 1.2454407 at rate 1e-3, interval 2 1.1822288 / 1.1731066 at 1e-5
(`<fast>/walk_512x512x64_fast/smoke_raw_history.jsonl`); `raw_a3_a1`: 1.2377 / 2.2913,
then 1.1036 / 2.0834 (`smoke_raw_a3_a1_history.jsonl` beside it). The criterion is a
finite loss at every interval; the values differ by host. An early-fusion input configuration's
`dev_indices` must leave out every refused validation scene, since its loader reads a
residual for every chip of the range (`docs/external_scenes.md` section 10); the end-to-end run
gave it 1 to 1 on the fast stand-in.

### S8. The non-learned baselines

Score the five non-learned baselines (R0, R1, R2 on the raw chip; N_A1, N_A3 on the residual
chips) on the validation chips that have residuals, before any model is tuned:

```bash
python scripts/segmenter/score_chips.py --chips-dir <chip set> --residual-dir <residual chip set> \
    --scenes-dir $LSL_DATA_ROOT/<set> --indices <dev chips with residuals> --workers 8 \
    --scene-px <H> --out-dir $LSL_RUNS_ROOT/<run>/scores/references
```

Expect `per_chip.jsonl`, `common_region/` and `regions/` in the output folder. A chip of
a refused scene cannot be scored by them: leave it out of `--indices`. On another split
give `--reserved-range LO HI` (default `2400 3000`), and on a scene grid that is not
4 x 4 [cells](glossary.md), `--frames-per-rate` (`docs/external_scenes.md` section 7).

### S9. Score the models

Over the baselines' common evaluation region, on the same chips:

```bash
python scripts/segmenter/score_chips.py --chips-dir <chip set> --residual-dir <residual chip set> \
    --scenes-dir $LSL_DATA_ROOT/<set> --indices <dev chips with residuals> --workers 8 --scene-px <H> \
    --checkpoint $LSL_RUNS_ROOT/<run>/smoke_raw/models/ep002.pth --arm raw \
    --common-region $LSL_RUNS_ROOT/<run>/scores/references/common_region \
    --regions $LSL_RUNS_ROOT/<run>/scores/references/regions --device cuda --batch-size 2 \
    --out-dir $LSL_RUNS_ROOT/<run>/scores/smoke_raw
python scripts/segmenter/score_chips.py --summarize <references>/per_chip.jsonl <smoke_raw>/per_chip.jsonl \
    <smoke_raw_a3_a1>/per_chip.jsonl --split development --out $LSL_RUNS_ROOT/<run>/scores/summary_dev.json
```

The `raw` model on every validation chip, refused scenes included, over the whole chip
(no `--common-region`, no `--regions`):

```bash
python scripts/segmenter/score_chips.py --chips-dir <chip set> --residual-dir <residual chip set> \
    --scenes-dir $LSL_DATA_ROOT/<set> --indices <every dev chip> --workers 8 --scene-px <H> \
    --checkpoint $LSL_RUNS_ROOT/<run>/smoke_raw/models/ep002.pth --arm raw --device cuda --batch-size 2 \
    --out-dir $LSL_RUNS_ROOT/<run>/scores/smoke_raw_every_dev_chip
python scripts/segmenter/score_chips.py --summarize $LSL_RUNS_ROOT/<run>/scores/smoke_raw_every_dev_chip/per_chip.jsonl \
    --split development --out $LSL_RUNS_ROOT/<run>/scores/summary_smoke_raw_every_dev_chip.json
```

Expect `ep002.pth: 4 chips, 0 already done, 4 to score as S3_raw on cpu` (or `cuda`),
`4/4 chips, wall 4 s, 1.01 s a chip, eta 0 s` on the fast stand-in on a CPU (its log,
which holds a path, is in the originating project only), and `model.json` and
`per_chip.jsonl` in the output folder. A refused scene's chip gets a line with
`common_region: null` and whole-chip voxel counts over 1 048 576 voxels
(`<item1>/per_chip.jsonl`); its numbers are not comparable with the baselines'
(`docs/external_scenes.md` section 10). `--summarize` writes `<out>.json`, `<out>.md` and
`<out>_lead.md`. On a two-interval smoke every recall in the summary is 0.000
(`<item1>/summary_raw_all_dev.md`); that shows the path runs and nothing more.

### S10. Long runs

Every run longer than a smoke goes through the run tooling (section R): smoke, state the
wall from the smoke's rate, launch detached, watch.

```bash
python scripts/run/launch_run.py --run-dir $LSL_RUNS_ROOT/<run>/train_raw --gpu 0 --wall-h <h> \
    --expect training_result.json --watch -- \
    python scripts/segmenter/train_chips.py --config <raw arm yaml> --output-root $LSL_RUNS_ROOT/<run>/train_raw
```

## R. The run tooling

`scripts/run/` holds four Python commands (`scripts/run/README.md` has every flag, the
run folder's files, and a worked example); their settings are in
`configs/run/run_tooling.yaml`. One host and one GPU a run; nothing opens a connection to
another host.

- `launch_run.py --run-dir D --gpu {N|GPU-UUID|none} --wall-h H --expect F ... [--watch] -- CMD ...`
  starts one command detached (new session, stdin from `/dev/null`, stdout and stderr to
  `job.log`, SIGHUP ignored) after writing `job.pid` and `job_record.json`. The four
  arguments before `--` have no default. It refuses, with exit 4, while `job.pid` names a
  live job, and with exit 3 a GPU that `nvidia-smi` shows with a compute process (unless
  `--allow-busy-gpu`). The job gets `CUDA_VISIBLE_DEVICES` as given.
- `job_record.json` holds the commit and `git status --porcelain`, the host, the GPU's
  index, UUID, name and memory, the env's name and the sha256 of its `pip freeze`
  (beside it in `pip_freeze.txt`), the command, the stated wall, and, when the command
  has `--config <yaml>`, that file's path, sha256 and text. It is not the trainer's
  `run_record.json`, which the trainer writes into its own output folder.
- `supervise_job.py`, started by the launcher, writes `job_exit.json` and then `DONE`
  (exit 0 with every expected output present) or `FAILED` with the reason.
- `watch_run.py --run-dir D` prints a line every 300 s and an `ALERT` line on 1200 s of
  log silence, on an end without the expected output, and past 1.5 times the stated wall;
  it stops when `job_exit.json` appears or at its bound.
- `run_status.py [--runs-root R]` prints one line a run folder under the runs root
  (default `LSL_RUNS_ROOT`): host, GPU, state (`running`, `done`, `failed`,
  `stale-pidfile`, `unknown`), the trainer's last `epoch` (an interval under `permutation_stream`), wall taken against wall stated, alerts. It
  reads files only, so on a shared filesystem it shows every workstation's runs.

To stop a job and every process it started: `kill -TERM -- -$(cat <run dir>/job.pid)` on
its host.

**What GPUs the tooling has met.** One. At this package's validation the Stage 3 smoke
and the scoring of its weights were each started with `launch_run.py --gpu 0 ... --watch`
on the development workstation's GPU. `job_record.json` named the GPU as `nvidia-smi`
does: `NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU`, 24463 MiB, index 0, with
its UUID. The watcher printed a line at each check and stopped on `DONE` with no
`ALERT`, and `run_status.py` printed one line a run: the host, that GPU, `done`, and the
wall taken against the wall stated (0.25x for the smoke, 0.01x for the scoring). Those
records are in the originating project; they name the host and its folders. Otherwise
the tooling's tests ran with a stub `nvidia-smi` on the development workstation and on
one other Linux host, and no test can start a real run. A GB10, an A100 and an H200 have
not met it. On first use of a GPU type, read `job_record.json` and `run_status.py`'s
line and check the GPU's name, memory and index against `nvidia-smi`.

`env_name` in `job_record.json` is the active conda env's name (`CONDA_DEFAULT_ENV`),
else the venv's folder name, else the Python prefix's: start a job from its own
activated env. At validation a job ran one env's Python by its full path from a shell
where conda's `base` was active, and `env_name` read `base`; `command_executable` and
the `pip freeze` sha256 beside it named the env that ran.

## Stage 1 and the classifier

Steps 5 to 9 are the earlier package's, for Stage 1 (the region-proposal model) and Stage 2 (the
classifier) on the synthetic swarm sets. They also train and evaluate the earlier
standalone segmenter (`segmenter_volseg_ep19`, `configs/segmenter/default.yaml`), which is
kept for the record and is not Stage 3. The `# expect:` lines are the original weights'
results, read from the earlier package's validation records, which are in the
originating project and not in the package; the same targets are the manifests'
`val_metrics`. The times and memory figures are from the same records.

## 5. Generate smoke data

Small sets for checking that code runs (not for measuring anything):

```bash
lsl-generate --config configs/data/multi_target_swarm_128.yaml --output_root $LSL_DATA_ROOT/smoke_128 \
    --total_scenes 40 --batch_size 20 --num_workers 2 --save_gifs false
lsl-generate --config configs/data/multi_target_swarm_512_v2.yaml --output_root $LSL_DATA_ROOT/smoke_512 \
    --total_scenes 10 --batch_size 2 --num_workers 5
```

Use at least 40 scenes at 128x128: the classifier's stratified split fails with fewer
than two validation samples per class. The full datasets, needed to retrain and for the
full evaluation, with their sizes, seeds and walls, are in `docs/data.md`:

```bash
lsl-generate --config configs/data/multi_target_swarm_512_v2.yaml     # gate + pipeline: 3,000 scenes
# swarm_128x128x64 (classifier and the earlier segmenter): six invocations, as originally generated
for s in "0 3334" "3334 3333" "6667 3333" "10000 6667" "16667 6667" "23334 6666"; do
  set -- $s
  lsl-generate --config configs/data/swarm_128.yaml --start_idx $1 --total_scenes $2
done
```

## 6. Load Stage 1 and the classifier in a notebook

Run from the repository root after steps 2 and 5. It needs weight files: the original
ones (step 3), or your own from step 8 (set the file names below to their paths, for
example `$LSL_RUNS_ROOT/gate/A_stem2_bs1/models/best_gate_model.pth`; absolute paths
are used as given).

```python
import os, glob
import numpy as np
import torch
from localizer.common.checkpoint_io import load_weights
from localizer.gate.model import build_segmenter_v0_7
from localizer.classifier.model import Mover3DCNNTrans

ck = os.environ["LSL_CKPT_ROOT"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
load = lambda m, f: load_weights(m, os.path.join(ck, f), map_location=dev).to(dev).eval()

GATE, CLF = ("gate_A_stem2_bs1_ep42.safetensors", "classifier_baseline_30k_ep64.safetensors")
gate = load(build_segmenter_v0_7(arm=2, nfeats=32, fusion="sum", stem_stride=2), GATE)
clf = load(Mover3DCNNTrans(t_dim=64, dropout_rate=0.5, attn_dropout=0.1, max_attn_len=2200,
                           head_type="flatten", return_logits=False, attn_type="full"), CLF)

# One 512x512 scene: uint8 (64, 512, 512) -> float (1, 1, 64, 512, 512) in [0, 1]
f = sorted(glob.glob(os.path.join(os.environ["LSL_DATA_ROOT"], "smoke_512", "data_all", "*.npy")))[0]
x = torch.from_numpy(np.load(f).astype(np.float32) / 255.0)[None, None].to(dev)

with torch.no_grad():
    logits = gate(x)                                         # (1, 1, 32, 128, 128)
    pos = torch.sigmoid(logits)[0, 0] > 0.5                  # (32, 128, 128)
    chips = pos.reshape(32, 4, 32, 4, 32).any(dim=(0, 2, 4)) # (4, 4) proposed 128 px chips
    for r, c in chips.nonzero().tolist():
        crop = x[..., r * 128:(r + 1) * 128, c * 128:(c + 1) * 128]   # (1, 1, 64, 128, 128)
        print(f"chip ({r},{c}) p_mover={clf(crop).item():.3f}")
```

Stage 3 is not part of this pipeline: it reads layered scenes in sensor counts with the
front end's residuals, not swarm scenes in [0, 1], and its weights are scored with
`scripts/segmenter/score_chips.py` (S9). On CPU the Stage 1 forward pass on one 512x512
scene takes seconds and several GB of RAM.

## 7. Run the pipeline evaluation (Stage 1 -> classifier)

This needs weight files. With no weights shipped, train first (step 8) and point the
scripts at your checkpoints by path; the defaults name the original files:

```bash
G=$LSL_RUNS_ROOT/gate/A_stem2_bs1/models/best_gate_model.pth          # gate (written from epoch 30 on)
C=$LSL_RUNS_ROOT/classifier/baseline_30k/models/best_classifier.pt    # classifier
S=$LSL_RUNS_ROOT/segmenter/default/models/best_3d_unet_model.pth      # the earlier standalone segmenter
```

On the smoke set (any tier; evaluates the 10 percent validation split, here one scene).
The 1-epoch smoke run of step 8 writes no `models/best_gate_model.pth` (Stage 1's
criterion starts at epoch 30), so use `models/last_epoch_model.pth`:

```bash
G=$LSL_RUNS_ROOT/gate/A_stem2_bs1/models/last_epoch_model.pth
lsl-system-eval --dataset smoke_512 --gate-ckpt A=$G --classifier-ckpt $C --out $LSL_RUNS_ROOT/system_eval_smoke.json
lsl-per-target-recall --dataset smoke_512 --gate-ckpt A=$G --classifier-ckpt $C --out $LSL_RUNS_ROOT/per_target_smoke.json
```

On the full 512x512 dataset (a GPU: Tier 1, or Tier 0 on GPU, whose Stage 1 inference takes
about twice as long). With your retrained checkpoints, add `--gate-ckpt A=$G` and
`--classifier-ckpt $C` to the first two commands, use `--gate-ckpt A=$G` in the rescore
and `--checkpoint $C` / `--checkpoint $S` in the last two. `specificity.py` exits with
code 2 whenever its counts differ from the original weights' counts, so expect that with
a retrained classifier unless it lands exactly on them:

```bash
lsl-system-eval --out $LSL_RUNS_ROOT/system_eval.json
# expect: A: system_recall=0.7147 FP/scene abs mean=0.00 ... S2spec@hardneg=0.988
lsl-per-target-recall --out $LSL_RUNS_ROOT/per_target_recall.json
# expect: A: per-target recall=0.9486 (3930/4143) lenient=0.9172 | loss: proposal-model-miss=27 S2-reject=186
python scripts/gate/rescore_percell.py --gate-ckpt A=gate_A_stem2_bs1_ep42.safetensors --out $LSL_RUNS_ROOT/rescore.json
# expect: A: sceneRecall@any=1.000 ... cellRecall@any=0.948 absentFlag@any mean=25.76 p95=64.0
python scripts/classifier/specificity.py
# expect: TP=1494 TN=1498 FP=2 FN=6 (needs swarm_128x128x64 under $LSL_DATA_ROOT)
python scripts/segmenter/evaluate.py --config configs/segmenter/default.yaml \
    --checkpoint segmenter_volseg_ep19.safetensors --out $LSL_RUNS_ROOT/segmenter_eval.json
# expect: val: loss=0.0339 dice=0.3909 iou=0.3183 (the earlier standalone segmenter, not Stage 3)
```

The defaults are the shipped checkpoints and `multi_target_swarm_512x512x64`; override
with `--gate-ckpt LABEL=FILE` (repeatable), `--classifier-ckpt FILE`, `--dataset NAME`.
The pipeline code assumes 512x512 scenes (a fixed 4 x 4 chip grid). The tolerances for
"reproduced" are in `docs/results.md`, section 7. The last two checks need
`swarm_128x128x64`, regenerated as `docs/data.md` describes (the segmenter check reads
only indices 0 to 2499, the classifier check a 3,000-scene validation split drawn from
all 30,000).

## 8. Train Stage 1 and the classifier

One-epoch smoke runs (any tier; prove the training path, not quality):

```bash
lsl-train-gate --config configs/gate/A_stem2_bs1.yaml --data_root $LSL_DATA_ROOT/smoke_128 \
    --subset_size 40 --num_epochs 1
lsl-train-classifier --config configs/classifier/baseline_30k.yaml --data_root $LSL_DATA_ROOT/smoke_128 \
    --num_epochs 1
lsl-train-segmenter --config configs/segmenter/default.yaml --data_root $LSL_DATA_ROOT/smoke_128 \
    --subset_size 40 --num_epochs 1          # the earlier standalone segmenter, not Stage 3
```

Full training with the shipped recipes (Stage 1 on Tier 1; datasets from
`docs/data.md`). Launch each through the run tooling (section R) once its smoke has
given a rate:

```bash
lsl-train-gate --config configs/gate/A_stem2_bs1.yaml 2>&1 | tee gate_train.log            # 512x512
lsl-train-classifier --config configs/classifier/baseline_30k.yaml 2>&1 | tee cls_train.log  # swarm_128x128x64
```

Times and targets (targets: the manifests' `val_metrics`; tolerances: `docs/results.md`,
section 7):

| Model | Time | Target |
|---|---|---|
| Stage 1 | 50 epochs x about 1,478 s = about 20.5 h on a 24 GB GPU, Tier 1 (an estimate: one epoch measured on the development workstation's GPU, times 50) | per-cell recall (k = 1) 0.9485, absent-cell false-positive rate 0.4024 (rescore); group-level recall 0.9486 (3930 of 4143; a group is a 3D connected component of the ground-truth mask) with the classifier |
| Classifier | 1,052 s per epoch, measured in the original run on a GB10 training node (the selected epoch 64 at about 18.7 h) | validation accuracy 0.9973; TP / TN / FP / FN 1494 / 1498 / 2 / 6 (`scripts/classifier/specificity.py`) |

Before you train, know that:

- **Stage 1:** the shipped recipe converges, by seed, to one of two distinct solutions; a
  retrain can land in the high-false-negative solution (high miss rate). Run at least 3
  seeds (`--seed`) and select on end-to-end recall (Stage 1 -> classifier),
  not the logged `cluster_recall` (`docs/limitations.md`, "Carried from the earlier package").
- **Stage 1 on Tier 0:** training with the reference Mamba needs 33.4 GiB of GPU memory at
  512x512, more than a 24 GB card (`docs/environment.md`).
- **Stage 1, L3 recipe** (`configs/gate/ladder_L3.yaml`): collapses after about epoch 3;
  read it at its early peak (`best_stage1_seg_model_by_recall_at_15.pth`).
- **Classifier:** in the original run validation accuracy sat at chance for the first 12
  epochs before rising; a flat start is expected.

Trainers log to stdout and stderr (hence `tee`); they write no log file.

## 9. Where outputs land

| Producer | Location |
|---|---|
| `lsl-generate` | `$LSL_DATA_ROOT/<dataset>/{data_all,label_msk}/` (config `dataset:`), or `--output_root` |
| `lsl-train-gate` | `$LSL_RUNS_ROOT/<run_name>/` (config `run_name:`, e.g. `gate/A_stem2_bs1`): `models/best_gate_model.pth` (Stage 1's criterion, when a qualifying epoch exists), `models/best_stage1_seg_model_by_recall_at_15.pth`, `models/last_epoch_model.pth`, `training_history.json`, `stats_*.csv`, `learning-curve_*.png`, `generated_files/` |
| `lsl-train-classifier` | `$LSL_RUNS_ROOT/classifier/<name>/`: `models/best_classifier.pt`, history JSON |
| `lsl-train-segmenter` (earlier standalone) | `$LSL_RUNS_ROOT/segmenter/<name>/`: `models/best_3d_unet_model.pth`, `training_history.json`, `stats_*.csv`, plots |
| `scripts/segmenter/train_chips.py` (Stage 3) | `--output-root`, else `$LSL_RUNS_ROOT/<run_name>/`: `models/ep<nnn>.pth`, `models/last.pt` (for `--resume`), `history.jsonl`, `run_record.json`, `training_result.json`; with `--probe-steps`, `probe_result.json` and `probe_steps.jsonl` |
| `scripts/segmenter/score_chips.py` | `--out-dir`: `per_chip.jsonl`, `run_args.json`, and `common_region/`, `regions/` (baselines) or `model.json` (a model); `--summarize` writes `--out` with `.md` and `_lead.md` beside it |
| `scripts/run/launch_run.py` | `--run-dir`: `job.pid`, `job_record.json`, `pip_freeze.txt`, `job.log`, `job_exit.json`, `DONE` or `FAILED`, `ALERT`, `watch.log` |
| evaluation scripts | the `--out` JSON you pass; summary lines on stdout |

To promote a new checkpoint, copy it to `$LSL_CKPT_ROOT` under a new name and write a
`checkpoints/<name>.json` manifest with its sha256, config, data and metrics, following
the existing ones. Do not overwrite or edit the shipped manifests.
