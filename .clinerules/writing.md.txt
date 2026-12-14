---
paths:
  - "docs/**"
  - "Planning/**"
  - "Specs/**"
  - "Results-Handoffs/**"
---

# Writing

The whole text is `Planning/conventions.md` sections 8 and 9.

- ASCII only. No emojis, smart quotes, long dashes, arrows, superscripts, or Greek
  letters: write `->`, `+/-`, `>=`, `512x512`, and spell out `sigma`.
- Plain, direct, active voice. Paragraphs by default; bullets when the content is a
  list. The reader is an engineer or researcher in small-target detection in overhead
  video, smart and busy.
- Standard machine-learning terminology, with nothing that clashes with it
  (`Planning/conventions.md` section 9). An epoch is one pass over the training set;
  validation data is what checkpoints and thresholds are selected on; test data is
  touched by no training and no selection. A metric is named with what it is computed
  over, how it is averaged, the threshold, and the split. Identifiers keep their words;
  `docs/glossary.md` says what each means.
- Say the number and what it counts. In Stage 3 recall is of counted visible
  target-frames; elsewhere a target is a 3D connected group unless the text says mover.
  `docs/glossary.md` defines target-frame, target, and the project's other names.
- Every number names the file it was read from in this task.
- A result read from metrics is shown in tables and plots, not only stated
  (`Planning/conventions.md` section 8.1): a table for each set of numbers compared,
  and a plot where the shape carries the result, drawn from the committed result files.
- Claim what was tested. "Not productive for values in [8, 93]" is a result; "falsified"
  is a claim about every value nobody ran.
- Banned: "honest", "bites", "free lunch", "this is exactly where", "this is precisely
  why", and "X is where Y lives". Avoid "delve", "leverage" as a verb, and "robust" as
  filler.
- After a framing changes in a document, search the whole document for the old one.

**Handoffs** (`Results-Handoffs/handoff_NNNN_<phase>_<topic>.md`, from 1001): a header
table (phase, spec and section, date, commit, host, GPU, env, and a trained model's seed);
what was built; how to run it; test counts; each exit criterion restated with the number
that meets it, or plainly not met and what it would take; choices against the spec's
open items with their config keys; deviations; known limitations; what the next phase
needs, with proposals for `Planning/`. Results, not the story of deciding. Figures are
embedded where their result is discussed, each with a one-line italic caption. The
files the numbers came from are committed under `Results-Handoffs/data/<handoff name>/`.

**Specs and briefs** (`Specs/`, from 1001): a status line, decisions `D1`, `D2`, ...,
phases with exit criteria that state the property guarded, and planning's expectations
written before the work. A change after approval is a dated note at the end.

**The roadmap** stays short: a status cell is the date, the commit, one or two sentences,
and the handoff's name; a change-log row is at most two sentences.
