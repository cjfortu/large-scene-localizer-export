# Run tooling

Four commands that start a long training or scoring job detached on the host they
are run on, record what it ran, watch it, and list every run under a runs root. One
host and one GPU a run. Nothing here opens a connection to another host: every
command reads and writes files in the run folder, so on a shared filesystem the
status of every workstation's runs can be read from any one of them.

Tunables (watch interval, silence limit, the 1.5 wall factor, the epoch regex) are in
`configs/run/run_tooling.yaml`, with the reason for each value. Every command takes
`--settings <yaml>` to use another file.

## The commands

| Command | What it does |
|---|---|
| `launch_run.py` | Starts one command detached (new session, stdin from `/dev/null`, stdout and stderr to `job.log`, SIGHUP ignored) on one GPU, after writing the run record. Refuses a second start while the pidfile names a live job, and a GPU that already has a compute process. |
| `supervise_job.py` | Started by the launcher, never by hand. Runs the command, waits for it, writes `job_exit.json`, then `DONE` (exit 0 and every expected output present) or `FAILED`. |
| `watch_run.py` | Prints a line every interval (300 s by default) and an `ALERT` line on log silence, on an end without the output file, and past 1.5 times the stated wall. Stops when the exit file appears or at its bound. |
| `run_status.py` | One line a run under a runs root: host, GPU, state, last epoch, wall taken against wall stated, alerts. The epoch is the trainer's epoch count (one pass over the training set under `train_order: shuffle`; an interval of 225 optimizer steps under `permutation_stream`). |

`launch_run.py` flags:

- `--run-dir DIR` (required, no default): the run folder, created if absent.
- `--gpu N|GPU-UUID|none` (required): one GPU as `nvidia-smi` lists it, or `none` for the
  CPU. The job gets `CUDA_VISIBLE_DEVICES` as given (empty for `none`) and
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so an index is the GPU `nvidia-smi` shows under it.
- `--wall-h H` (required): the stated wall in hours, from a smoke's measured rate.
- `--expect FILE [FILE ...]` (required): the output files the job must leave; relative
  paths are under the run folder.
- `--silence-s S`: seconds of log silence before the watcher alerts (default 1200).
- `--workdir DIR`: the folder the command runs in and whose git state is recorded
  (default the current folder; run from the repository root).
- `--allow-busy-gpu`: start even when `nvidia-smi` shows a compute process on the GPU.
- `--watch`: also start `watch_run.py` detached, writing `watch.log`.
- `-- COMMAND ...`: the job's command line, after `--`.

Exit codes: 0 started, 2 bad arguments, 3 refused (GPU, a missing program or config,
settings), 4 refused because the pidfile names a live job (or a job of another host).

`watch_run.py --run-dir DIR [--interval-s S] [--silence-s S] [--max-checks N]`. Exit 0
when the job ended `DONE` with no ALERT, 1 otherwise.

`run_status.py [--runs-root DIR] [--max-depth N] [--epoch-regex RE]`. The runs root
defaults to `LSL_RUNS_ROOT`; with neither, it refuses.

## The run folder

| File | Written by | When |
|---|---|---|
| `job.pid` | launcher | First; then the supervisor's pid, the leader of the job's process group. |
| `job_record.json`, `pip_freeze.txt` | launcher | Before the job starts. |
| `job.log` | the job and the supervisor | While it runs. |
| `job_exit.json` | supervisor | When the job ends: exit code, end time, each expected output's presence. |
| `DONE` or `FAILED` | supervisor | After `job_exit.json`, with the reason. |
| `ALERT` | watcher | Every ALERT line, appended. |
| `watch.pid`, `watch.log` | launcher with `--watch` | With the job. |
| `launch_history/<k>/` | launcher | The files above of an earlier launch into the same folder (a resume). |

The run record holds: the commit (`git rev-parse HEAD`) and `git status --porcelain` of
the working folder (or `not a git checkout`), the host, the GPU's index, UUID, name and
memory (or `none`) with any compute process seen on it, the env's name and the sha256 of
its `pip freeze`, the command, the interpreter that ran the launcher, the stated wall,
the silence limit, the expected outputs, the start time, and, when the command has
`--config <yaml>`, that file's path, sha256 and text. The launcher records the env of the
interpreter that runs it: run it with the job's env active.

A training run's record is `job_record.json`, not `run_record.json`: the trainer
(`scripts/segmenter/train_chips.py`) writes its own `run_record.json`, with the config as
it resolved it, into its output folder.

States in `run_status.py`: `running`, `done`, `failed`, `stale-pidfile` (no exit file and
the pid is not a live job: killed with SIGKILL, or the host restarted), `unknown` (no
readable run record). A run's pid is checked only on the host its record names; from any
other host the `pid` column reads `unchecked` and the state comes from the files. The
`epoch` column is the last finished epoch: the trainer's `[epoch N] wall train=...` line,
which it logs once an epoch is trained, scored and checkpointed. A scoring job shows `-`.

## Worked example

A smoke first, then the full run with its wall stated from the smoke's rate:

```bash
cd <repo>
conda activate <env>
nvidia-smi                                  # pick a GPU with no compute process

python scripts/run/launch_run.py --run-dir <runs_root>/smoke_raw --gpu 0 --wall-h 0.5 \
    --expect probe_result.json -- \
    python scripts/segmenter/train_chips.py --config configs/segmenter/chips_raw.yaml \
    --output-root <runs_root>/smoke_raw --probe-steps 200
python scripts/run/watch_run.py --run-dir <runs_root>/smoke_raw --interval-s 30

python scripts/run/launch_run.py --run-dir <runs_root>/my_run --gpu 0 --wall-h 30 \
    --expect training_result.json --watch -- \
    python scripts/segmenter/train_chips.py --config configs/segmenter/chips_raw.yaml \
    --output-root <runs_root>/my_run
```

The terminal and the remote-desktop session can then be closed. Later, from any
workstation that mounts the runs root:

```bash
python scripts/run/run_status.py --runs-root <runs_root>
tail -n 3 <runs_root>/my_run/watch.log
cat <runs_root>/my_run/ALERT                 # present only if a watcher raised one
```

To stop the job and every process it started (DataLoader workers included), on its
host: `kill -TERM -- -$(cat <runs_root>/my_run/job.pid)`. The supervisor records the
signal in `job_exit.json` and writes `FAILED`. To resume, launch again into the same run
folder with the trainer's `--resume`; the earlier launch's files move to
`launch_history/1/`.

On an `ALERT`: read `job.log` before anything else. Silence with the GPU idle in
`nvidia-smi` (power near idle, no compute process) is a stall: save the log, stop the
job, and resume it. Past 1.5 times the wall: compare the epoch rate in the log with the
smoke's, and state a new wall or stop. An end without the output file: the job's last
lines say why.
