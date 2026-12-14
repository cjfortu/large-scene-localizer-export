# The working loop

**Two sessions, kept apart by role.** The planning session writes and reviews: documents
in `Planning/`, specs and briefs in `Specs/`, exit criteria, reviews of handoffs. It
writes no code, no tests, and no handoff. The implementation session builds: code,
tests, configs, the handoff in `Results-Handoffs/`, and the roadmap's status cells.
Each works in its own clone, which its `CLAUDE.local.md` names. Both pull before work
and before a push, and stage by naming paths (`git add <path>`), never with
`git add -A` or `git commit -a`, so that a commit holds only what its session wrote.

**One phase a session.** A phase is scoped to fit one session's context; a second phase
in the same session runs out of context partway and leaves no handoff. An
implementation session:

1. Reads the three files (`CLAUDE.md`).
2. Implements on `main`.
3. Runs the CPU suite (`CUDA_VISIBLE_DEVICES="" pytest tests/`): green.
4. Writes the handoff (`Planning/conventions.md` section 8).
5. Updates the roadmap: status, date, commit, the handoff's name, and anything that
   changes a later phase.
6. Commits, pushes, lists what is left uncommitted (untracked files included), stops.

The skills `/start-phase`, `/close-phase`, `/launch-run`, and `/check-runs`
(implementation) and `/plan-brief` and `/review-handoff` (planning) hold these steps.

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

**Subagents.** A session may start the subagents of `.claude/agents/`. Only the session
edits the roadmap, writes the handoff, commits, or pushes; a subagent changes no git
state and edits only the files it was given, and its work is checked as a handoff is.
Pass no model when starting one; the conventions' section 2 says where it is set.

**Review.** A handoff is reviewed in a planning session, never by the session that
built the phase, and on a model other than the one that built it where the site offers
two. The review recomputes what the handoff's result files allow and reads the diff.
