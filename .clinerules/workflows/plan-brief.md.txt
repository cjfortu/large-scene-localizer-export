# plan-brief

Draft a brief or spec for the owner. Plan mode, a planning task; no code.

1. `git pull --ff-only`. Read `Planning/conventions.md` and `Planning/roadmap.md` whole.
2. Write in the chat the question the owner asked, in one or two sentences, and ask
   if it is not clear.
3. Read the record the question touches: the roadmap's rows, the specs and handoffs
   named there, their result files, the `docs/` pages, and the code the work would
   change. Every number you will write is read now from a file, and you note the file.
4. Draft `Specs/brief_NNNN_<topic>.md` (one-off work that changes no model decision) or
   `Specs/spec_NNNN_<topic>.md` (a component), from 1001, next free number: a status
   line that says it awaits the owner's approval; what the owner asked; what planning
   read; decisions `D1`, `D2`, ...; phases, each with exit criteria that state the
   property guarded and not a tool's output; the hosts and GPUs it needs; open items
   left to implementation; expectations written before the work, as numbers where it
   can; what is not in it.
5. Check each threshold you carry from earlier data against what the metric can reach on
   the data at hand. A check that gates a step that cannot be undone writes its output
   to a named file first.
6. Add the workstream or phase rows to the roadmap as `spec drafted`, and a change-log
   row. Commit and push the brief and the roadmap together.
7. Stop. Tell the owner the brief's path and what it needs approved. Nothing is built
   until the owner approves it.
