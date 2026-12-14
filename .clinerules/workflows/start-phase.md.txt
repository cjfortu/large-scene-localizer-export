# start-phase

Start the roadmap's current phase in Act mode. One phase in this task.

1. Run `git pull --ff-only` and `git status`. If the tree holds uncommitted work you did
   not make, stop and tell the owner what it is.
2. Read `Planning/conventions.md` whole, then `Planning/roadmap.md` whole, then the spec
   or brief section the current phase names (WS101's phases are in the roadmap itself).
   If any file name ends in `.py.txt`, stop: the tree is not restored.
3. Write in the chat, in a few lines: the phase, its exit criteria as the spec words
   them, the hosts and GPUs the owner named for it, and the expectations the spec wrote
   before the work. If the phase needs a host, GPU, deletion, or site detail the owner
   has not granted, stop and ask now.
4. Read the code and data the phase touches before changing anything. A claim that a
   step does not depend on another lists the scripts between the data and the output,
   each one read.
5. Begin the phase's first step. Keep a running list of every file you create or
   change, every number you will report with the file it comes from, and every choice
   you make against the spec's open items; `close-phase` needs all three.
