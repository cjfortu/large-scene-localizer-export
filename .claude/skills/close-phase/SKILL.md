---
name: close-phase
description: Close the phase this session built - suite, handoff, roadmap cell, commit, push. The implementation session starts it, in the session that built the phase.
disable-model-invocation: true
---

# close-phase

Close the phase this session built. The implementation session, the same session.

1. Run the CPU suite: `CUDA_VISIBLE_DEVICES="" pytest tests/`. It must be green. Record
   passed, skipped (with the reason), failed, and the runtime. If the phase changed
   `src/localizer/` outside `synth`, the `gpu`-marked tests run on a GPU the owner
   named; record the host, GPU, env, and counts.
2. Copy the files the handoff's numbers come from, unchanged, into
   `Results-Handoffs/data/<handoff name without .md>/`: JSON, CSV, Markdown only, about
   1 MB a file and 5 MB in all; a larger file stays under the runs root and the handoff
   says so. Nothing there that section 3.3 of the conventions forbids.
3. Write `Results-Handoffs/handoff_NNNN_<phase>_<topic>.md` (from 1001, next free
   number) by `Planning/conventions.md` section 8: header table, what was built, how to
   run it, test results, each exit criterion restated with the number that meets it
   (re-read the criterion's text first and confirm the number is on the metric it
   names), choices with config keys, deviations, known limitations, what the next phase
   needs with proposals for `Planning/`. Every number names its file.
4. Update the phase's status cell in `Planning/roadmap.md`: date, commit (or "the close
   commit of" the handoff), one or two sentences of result, the handoff's name. Add a
   change-log row of at most two sentences. Write anything that changes a later phase in
   that phase's notes.
5. Check: no weights, data, logs, or run folders staged (`git status`); ASCII in what
   you wrote.
6. Stage by naming paths (`git add <path>`), never `git add -A`. Commit with an
   imperative subject under 72 characters and a body that says why; no reference to an
   AI assistant and no co-author trailer. Pull with `--ff-only`, push.
7. List everything still uncommitted, untracked files included (`git status
   --porcelain --ignored`). Commit it, leave it ignored on purpose, or name it in the
   handoff (then commit that). Stop. The review is the planning session's.
