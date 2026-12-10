# Result files: external scenes, the stand-in walks, and the Stage 3 path

The files below are copied unchanged, byte for byte, from the originating project's
record; each sits under the name of the record folder it came from, with its own path
inside that folder. Pages that cite them: `docs/external_scenes.md` (ES),
`docs/limitations.md` (LIM), `docs/runbook.md` (RB).

The stand-ins are 16 synthetic scenes each, made by `scripts/data/make_stand_in_scenes.py`
and walked by `scripts/data/walk_stand_in.py` on the development workstation's CPU.
`<set>` names the stand-in: `512x512x64`, `384x384x64`, `512x512x48`, `640x640x64`,
`512x512x96` (targets at 3 to 5 px/frame), `512x512x64_fast` (8 to 10 px/frame).

## handoff_0019_ws6-p6-1_stage3-chip-code-and-references/

- `pos_weight.json`: the class balance of the first synthetic training chip set
  (`every_voxel.pos_weight` 641.146, the value in `configs/segmenter/chips_raw.yaml`). ES
  section 9.

## handoff_0035_ws7-p7-1_external-scenes-and-run-tooling/

- `pointing_sign_check.txt`: the pointing file's sign checked on two followed scenes of
  `layered_v2_512x512x64` (RMS of frame 0 against frame 63 under each sign, the
  alignment's error with the path, negated, and zero). ES sections 4 and 6.6.
- `pointing_error_512x512x64/pointing_error.csv`: the alignment's error on the 512x512x64
  stand-in with the exact pointing path, none, and the path corrupted by an offset, a
  drift and jitter; one row a scene and case. ES section 4, LIM "What no one has measured".
- `walk_<set>/pos_weight.json` (512x512x64, 384x384x64, 512x512x48, 640x640x64, and
  512x512x96 without scene 7): `pos_weight` on each stand-in's training chips. ES
  section 9.
- `walk_<set>/smoke_raw_history.jsonl`, `smoke_raw_a3_a1_history.jsonl` (512x512x64,
  384x384x64, 512x512x48, 640x640x64): the two-epoch smokes' losses and metrics, one line
  an epoch. ES section 11.

## handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/

- `checker/512x512x64_fast.txt`, `checker/512x512x96.txt`: the checker's summary line on
  the two stand-ins with refused scenes. ES section 6.6, LIM C8, RB S1.
- `checker_real/layered_v2_512x512x64_0-99.txt`: the checker's summary line on scenes 0
  to 99 of `layered_v2_512x512x64`. ES section 8, RB S2.
- `make_512x512x64_fast/stand_in_summary.json`, `make_512x512x96/stand_in_summary.json`:
  each stand-in's scenes, modes, followed counts, target speeds and line-of-sight travel.
  ES section 6.6, LIM C8, RB S1.
- `walk_<set>/front_end.jsonl` (512x512x64_fast, 512x512x96): the residual writer's log,
  one line a scene, with the refusals and their reasons. ES sections 6.6 and 11, LIM C8,
  RB S3.
- `walk_<set>/pos_weight_raw.json`, `pos_weight_raw_a3_a1.json` (512x512x64_fast,
  512x512x96): each arm's training chip count and `pos_weight`. ES sections 9 and 11,
  RB S5 and S6.
- `walk_<set>/smoke_raw_history.jsonl`, `smoke_raw_a3_a1_history.jsonl`
  (512x512x64_fast, 512x512x96): the two-epoch smokes' losses. ES section 11, RB S7.
- `walk_512x512x64_fast/summary_dev.md`: the references and both smokes on the
  development chips that have residuals. ES section 11.

## handoff_0037_ws7-p7-2_documents-and-kit/

- `note2_item1_raw_on_refused_scenes/per_chip.jsonl`: the `raw` smoke of the fast
  stand-in scored on all four development chips over the whole chip, refused scenes'
  chips included. ES sections 10 and 11, LIM "Known gaps in the Stage 3 path", RB S9.
- `note2_item1_raw_on_refused_scenes/model.json`: the weights and arm of that scoring.
  ES section 11.
- `note2_item1_raw_on_refused_scenes/summary_raw_all_dev.md`: its summary over the
  model's own counted region. ES section 11, RB S9.
- `note2_item1_raw_on_refused_scenes/walk_smoke_raw_per_chip_common_region.jsonl`: the
  same weights on chips 1 and 3 as the walk scored them, over the references' common
  region. ES sections 10 and 11.
