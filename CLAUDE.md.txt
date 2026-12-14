# Start here

This repository is a staged learned pipeline that detects small moving targets, one to a
few pixels across, in overhead video volumes (frames x height x width). Stage 1, the
region-proposal model, proposes 128 x 128 px regions; Stage 2, the classifier, keeps or
drops each chip; Stage 3, the segmenter, predicts the target voxels of a 128 x 128 x 64
chip from the chip alone or with the front end's residuals. It came as a package built
at another site on synthetic scenes; `docs/` says what it held, and nothing in `docs/`
was measured here. `docs/glossary.md` defines the project's names (stage, chip, target,
front end, residual) in standard terms.

**Which session this is.** Work here runs in two sessions of the terminal tool, each in
its own clone of the repository: the planning session and the implementation session
(`Planning/conventions.md` section 2). Each clone holds an untracked `CLAUDE.local.md`
of one line, which loads beside this file:
`This working copy is the planning session's.` or
`This working copy is the implementation session's.`
If neither line is in context, ask the owner which role this session holds before
writing anything. The planning session writes `Planning/` and `Specs/`,
sets exit criteria, and reviews handoffs; it writes no code, no tests, and no handoff.
The implementation session writes code, tests, configs, handoffs, and the roadmap's
status cells, one phase a session. `Planning/conventions.md` calls one session a task:
a planning task is a session in the planning role, a build task one in the
implementation role.

Before anything else in a session, in this order:

1. `git pull --ff-only`.
2. Read `Planning/conventions.md` whole.
3. Read `Planning/roadmap.md` whole.
4. Read the spec or brief, and its section, that the roadmap's current phase names.
   WS101, the bring-up, has no spec: its phases P101.1 and P101.2 and their exit
   criteria are in the roadmap, and they come first.

Do not start work before all three have been read. The roadmap is the only state that
crosses sessions; a session that changes state writes it there before it stops.

If file names in this tree end in `.py.txt`, `.sh.txt`, or `.ps1.txt`, the package has
not been restored. Stop and say so; `README.md`, "Restoring the transferred tree", is
the procedure, and it is the owner's to run.

Names cited in code comments and config headers, such as `spec_0005`, `handoff_0029`,
or `WS6 P6.2f`, belong to the originating project and are not in this repository.
`docs/record_index.md` says what each was. This repository numbers its own specs,
briefs, and handoffs from 1001 and its workstreams from WS101.

`.claude/rules/` holds the rules that load with this file, `.claude/skills/` the step
lists started by name, and `.claude/agents/` the subagents. `.clinerules/` holds the
same rules for the other tool of the conventions' section 2 and is not read here.
