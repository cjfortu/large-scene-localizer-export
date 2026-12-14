---
name: review-handoff
description: Review a phase's handoff against the repository and record the review. The planning session starts it, never the session that built the phase.
disable-model-invocation: true
---

# review-handoff

Review a phase's handoff. The planning session, never the session that built the phase;
on a model other than the one that built it where the site offers two.

1. Check that `CLAUDE.local.md` names this working copy the planning session's. If it
   names the implementation session, or is missing, stop and tell the owner.
   `git pull --ff-only`. Read `Planning/conventions.md`, `Planning/roadmap.md`, the
   spec or brief section of the phase, and the handoff whole.
2. Read the diff of the phase: `git log` and `git diff <phase base>..<close commit>`.
   Check that what the handoff says was changed is what changed, that no existing test
   was edited, that nothing that must not be committed was committed, and that
   `src/localizer/` changes outside `synth` have `gpu` test counts.
3. Recompute every number the result files allow, from
   `Results-Handoffs/data/<handoff>/`, and compare it with the handoff's text. Run what
   can be run cheaply (a test file, a summary script). Name each number you could not
   recompute and why.
4. Re-read each exit criterion and confirm the number meeting it is on the metric the
   criterion names. Read the rows the criteria did not ask about: the per-scene spread
   beside a micro-averaged number, the split by whether each upstream step succeeded.
5. Write the review as a dated section at the end of the spec or brief: accepted or
   not, what was checked, corrections, and planning's reading of what the result means
   for the next phase. Put any proposed change to `Planning/` as a proposal for the
   owner.
6. Update the roadmap: the acceptance in the phase's cell, the Next cell, a change-log
   row. Stage by path, commit, pull with `--ff-only`, push, stop.
