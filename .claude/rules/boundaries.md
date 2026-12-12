# Boundaries

**Not edited.** The four manifests under `checkpoints/` (weights trained here get
manifests of their own, under new names). The shipped configs under `configs/`: copy one
to a new name and change the copy, so the documents' numbers keep the configs they were
measured with. The historical factories in `src/localizer/gate/model.py`. No existing
test is edited to make a change pass.

**Never in git.** Weights (`.pt`, `.pth`, `.safetensors`), datasets, generated or
injected volumes, run folders, logs, wheels, credentials, tokens, `.env` files, and
`CLAUDE.local.md`. The exceptions are small `.npy` fixtures under `tests/data/`, handoff
figures, and a handoff's result files (`Planning/conventions.md` sections 8.1 and 8.2).

**The split.** Every scene belongs to exactly one of the validation, training, and test
sets, by index range, and scenes are numbered by the real collection they come from so
that two injections into one collection never sit on both sides of a split. Nothing is
tuned or trained on test scenes; a model reads them once, with its weights and threshold
frozen.

**Numbers.** Every number in a handoff, a spec, a roadmap cell, or a message to the
owner is read from a file this session opened, and the text names the file. Not from
memory, not from a summary, not from `docs/` as if it were a result of this repository.

**Long jobs.** A job that runs longer than a few minutes is launched with
`scripts/run/launch_run.py`: detached, on one GPU named in the command (`--gpu`), under
a stated wall (`--wall-h`) measured from a smoke test's rate (the real command on a tiny
input), with `--expect` naming its output files and `--watch` on. The launcher writes
`job_record.json` before the job starts. Use only the hosts and GPUs the owner named for
the phase; a GPU with another compute process on it is left alone.

**Site rules.** Until the owner has written section 3.3 of `Planning/conventions.md`,
a session about to put a host, a path, a collection, or a property of the real data into
a tracked file, a commit message, or a handoff stops and asks first.
