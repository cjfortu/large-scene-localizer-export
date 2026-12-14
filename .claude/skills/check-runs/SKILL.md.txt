---
name: check-runs
description: See where every run stands, and act on an alert. The implementation session starts it.
disable-model-invocation: true
---

# check-runs

See where every run stands, and act on an alert. The implementation session.

1. `python scripts/run/run_status.py --runs-root <runs_root>`. One line a run: host,
   GPU, state, last `epoch` (the trainer's count: one pass over the training set, or,
   for a Stage 3 config with `train_order: permutation_stream`, an interval of
   `epoch_chips` chips, 225 optimizer steps in the shipped T4 and T10 configs; see
   `docs/glossary.md`), wall taken against wall
   stated, alerts. On a shared runs root it shows every workstation's runs from this one;
   a pid is checked only on its own host.
2. For each run with an `ALERT` file or a state other than `running` or `done`, read
   the run folder: `ALERT`, `watch.log`, the tail of `job.log`, `job_exit.json`.
3. On an alert:
   - **Silence** (no log line past the limit): if the GPU is idle, the job has stalled.
     Copy `job.log` first, then kill the whole process group by the pid in `job.pid`,
     and resume from the last checkpoint with `/launch-run`.
   - **Past 1.5 times the stated wall:** the job is failed until shown otherwise. Compare
     its rate now with the smoke test's (the real command on a tiny input); if it is
     slower for a reason found (another job on the GPU, a slow disk), record the reason;
     if not, stop and tell the owner.
   - **Ended without its output file** (`FAILED`): read the end of `job.log` for the
     error; a crash of the host or a core dump goes to the owner before any rerun.
   - **`stale-pidfile`** (no exit file, the pid not live): the job was killed or the
     host restarted. Capture the log, then resume or relaunch.
4. A run that ended `DONE`: confirm its output files exist and read them; a marker is
   not a result.
5. Write what you found and did in the phase's notes, with the run folder and the time.
