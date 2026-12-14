# Result files: the front end

The files below are copied unchanged from the originating project's record; each folder is
named after the record it comes from.

- `handoff_0011_ws3-p3-3_front-end-on-tracked-scenes/tables.md`: every arm and way of the
  front end on development scenes 0 to 599 of `layered_v2_512x512x64`, by mode and
  cloud-layer count; the alignment with and without the pointing path; the exact runs; the
  cleaning; the cost. Cited by `docs/front_end.md` and `docs/results.md`.
- `handoff_0012_ws3-p3-4_residual-sets/tables.md`: every arm on held-out scenes 600 to 2999
  in the pointing way, with the development numbers beside them; the followed target apart;
  target-frames with no residual; the alignment; what each arm keeps of a target. Cited by
  `docs/front_end.md`, `docs/data.md` and `docs/results.md`.
- `handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/checker/512x512x96.txt` and
  `checker/512x512x64_fast.txt`: the scene checker's one-line verdict on the two stand-in
  sets. Cited by `docs/front_end.md`.
- `handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/make_512x512x96/stand_in_summary.json`
  and `make_512x512x64_fast/stand_in_summary.json`: each stand-in set's scenes, modes, target
  speeds and line-of-sight extents. Cited by `docs/front_end.md`.
- `handoff_0036_ws7-p7-1a_refused-scenes-and-raw-chips/walk_512x512x96/front_end.jsonl` and
  `walk_512x512x64_fast/front_end.jsonl`: the residual writer's line for each scene of the
  stand-ins' development and training ranges, refused or written. Cited by
  `docs/front_end.md` and `docs/results.md`.
