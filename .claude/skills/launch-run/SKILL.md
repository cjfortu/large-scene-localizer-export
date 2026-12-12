---
name: launch-run
description: Launch a long training or scoring job - smoke first, wall stated, launcher, watcher. The implementation session starts it, within a phase that calls for it.
disable-model-invocation: true
---

# launch-run

Launch a long training or scoring job. The implementation session, within a phase that
calls for it.

1. Confirm the host and GPU are ones the owner named for this phase, and that the GPU
   has no compute process: `nvidia-smi --query-compute-apps=pid,name --format=csv`.
   A GPU with another process on it is left alone.
2. Check every input exists on this host: the dataset and its hash list, the config
   (a copy under a new name, never a shipped config edited), any starting weights, and
   the env (`python -c "import localizer, torch; print(torch.cuda.is_available())"`).
3. Smoke first: the exact command on a tiny input on the same host, at the worker count
   the job will use (`scripts/segmenter/train_chips.py --probe-steps 2 --probe-dev-pass`
   for a training run). Read its rate from its output file.
4. State the wall from that rate, in hours, before launching. Write it in the session.
5. Launch from the repository root with the job's env active:
   `python scripts/run/launch_run.py --run-dir <runs_root>/<run> --gpu <index or UUID>
   --wall-h <h> --expect <output files> --watch -- <command>`.
   The run folder has no default and must be new or a resume of the same run.
6. Check it started: `job.pid`, `job_record.json` (commit, host, the GPU you named, env,
   config), and the first lines of `job.log`. Confirm the job's process is on the GPU
   you named.
7. Answer in the session: if this crashed or stalled now, would anyone know within
   thirty minutes? The watcher writes `ALERT` on silence, on an end without the output,
   and at 1.5 times the wall; `/check-runs` reads it.
8. Record the run in the phase's notes (the roadmap's cell or a state file
   `Results-Handoffs/session_NNNN_<phase>_state.md` if the phase spans sessions): host,
   GPU, run folder, stated wall, start time.
