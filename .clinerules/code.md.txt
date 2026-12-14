---
paths:
  - "src/**"
  - "scripts/**"
  - "tests/**"
  - "configs/**"
---

# Code and tests

The whole text is `Planning/conventions.md` sections 5 and 6; this is what a build task
applies to every line it writes under `src/`, `scripts/`, `tests/`, or `configs/`.

**Code.** Python >= 3.10. NumPy, vectorized: no Python loop over voxels or frames. Type
annotations on every public function and method. A docstring on every class, method,
and function: what it does, why it exists (what breaks without it), every input and
return with shape and named axis order (for example `(B, C, T, H, W)`), units, and
default, without restating a type the signature gives. Comments explain the algorithm in
the problem's terms: movers, chips, residuals, losses; `docs/glossary.md` defines the
project's names, the front end among them. Units everywhere: pixels, frames, px/frame,
GiB, seconds or hours.

**Config.** No magic numbers: a tunable lives in `configs/*.yaml` with a comment on why
that value, loaded into a dataclass. A shipped config is not edited; copy it to a new
name.

**Layering.** `pipeline -> {gate, classifier, common}`, `gate -> common`,
`classifier -> common`, `segmenter -> common`, `synth` imports nothing else from
`localizer` and no torch, `common` imports nothing else, no `__init__.py` imports
anything (`tests/test_layering.py`). The Stage 3 path loads no compiled Mamba kernel
(`tests/segmenter/test_stage3_without_kernels.py`).

**Determinism.** Every random draw of a generator comes from a seeded
`numpy.random.Generator`, per scene; never the global `numpy.random` state. The front
end's scripts set the BLAS thread count to one before NumPy is imported: keep that
order, since another count changes the last bits of the A3 residual.

**Fail loud.** Validate at module boundaries and name the bad value and what was
expected. No silent clamping.

**Tests.** Every public function has a unit test of its math. Shapes for every supported
input, the layering rule, a mask aligned with its volume through every crop, edge cases
(no mover, one mover, a mover on the border, a chip at the corner, crossing movers, a
batch of one), determinism (same seed and config, byte-identical output). Every
numerical assertion states its tolerance and where it came from. No test depends on the
host's CPU count. A resume test stated on the CPU has a `gpu`-marked counterpart. No existing
test is edited to make a change pass: a change to default output is shown by a
before-and-after run on one host, and the handoff lists every file that differs.

**Which suite.** The CPU suite, `CUDA_VISIBLE_DEVICES="" pytest tests/`, is green before
every handoff, with counts, runtime, and skips recorded. The `gpu`-marked tests run on a
GPU the owner named, in any phase that changed `src/localizer/` outside `synth`.

**Clean.** ASCII, no emojis, no reference to an AI assistant in code or comments.
