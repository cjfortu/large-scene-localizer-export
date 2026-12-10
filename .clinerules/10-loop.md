# The working loop

**Two modes, kept apart by task.** Plan mode writes and reviews: documents in
`Planning/`, specs and briefs in `Specs/`, exit criteria, reviews of handoffs. It writes
no code, no tests, and no handoff. Act mode builds: code, tests, configs, the handoff in
`Results-Handoffs/`, and the roadmap's status cells. One model serves both modes, so a
task is either a planning task or a build task, and says which in its first line.

**One phase a task.** A phase is scoped to fit one task's context; a second phase in the
same task runs out of context partway and leaves no handoff. A build task:

1. Reads the three files (`00-start.md`).
2. Implements on `main`.
3. Runs the CPU suite (`CUDA_VISIBLE_DEVICES="" pytest tests/`): green.
4. Writes the handoff (`Planning/conventions.md` section 8).
5. Updates the roadmap: status, date, commit, the handoff's name, and anything that
   changes a later phase.
6. Commits, pushes, lists what is left uncommitted (untracked files included), stops.

The workflows `start-phase`, `close-phase`, `plan-brief`, `review-handoff`,
`launch-run`, and `check-runs` hold these steps.

**Autonomy.** Once the owner has approved a spec or brief, a phase needs no go. Stop and
ask the owner only when:

- the spec is wrong or impossible as written and the fix is not cheap;
- a result contradicts a premise or a decision of the spec;
- an exit criterion cannot be met after a reasonable attempt;
- something unexpected in the environment: a hardware or kernel fault, data loss, a
  credential or network problem, a dataset copy that is not what the roadmap says, a
  host that differs from the conventions' section 4;
- the phase needs what only the owner grants: a GPU or host not named for it, a change
  to a shared environment, data outside the project's folders, a deletion, or anything
  the conventions' section 3.3 (site rules) covers;
- the next step cannot be undone or is expensive, and a handoff has just reported an
  anomaly that bears on it.

Everything else, open items of a spec included, is a decision: make it, record it in
the handoff, move on. Never quietly build a decision other than the spec's.

**Review.** A handoff is reviewed in a new Plan-mode task, on the alternate model when it
is available, and never in the task that wrote it. The review recomputes what the
handoff's result files allow and reads the diff.
