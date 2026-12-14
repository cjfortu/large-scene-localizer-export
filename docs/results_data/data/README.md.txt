# Result files: the datasets

The files below are copied unchanged from the originating project's record; each folder is
named after the record it comes from.

- `handoff_0010_ws4-p4-2_tracked-full-sets/SHA256SUMS_layered_v2_512x512x64`: the sha256 of
  every file of `layered_v2_512x512x64` as generated, 12000 lines (volume, mask, pointing
  file and record of 3000 scenes), paths relative to the set's folder. Check regenerated
  volumes, masks and pointing files against it; compare records numerically
  (`docs/data.md`, "Checking a regenerated set"). Cited by `docs/data.md`.
- `handoff_0048_ws7-p7-3b_build-and-validation/`: `sha256_x86_64.txt`, `sha256_aarch64.txt`,
  `records_x86_64.json` and `records_aarch64.json` from this package's validation, the same
  checks as the entries below and byte-equal to their files. Cited by `docs/data.md`.
- `handoff_0043_ws7-p7-3a_rebuild-and-validation/`: `sha256_x86_64.txt`, `sha256_aarch64.txt`,
  `records_x86_64.json` and `records_aarch64.json` from the previous build's validation, the same
  checks as the two entries below and byte-equal to their files. Cited by `docs/data.md`.
- `handoff_0038_ws7-p7-3_build-and-validation/sha256_x86_64.txt` and `sha256_aarch64.txt`: the
  `sha256sum -c` output for the volumes, masks and pointing files of scenes 0 to 7 of
  `layered_v2_512x512x64` regenerated from this package, on an x86-64 workstation and on an
  aarch64 GB10 node, against the list above; 24 of 24 OK on each. Cited by `docs/data.md`.
- `handoff_0038_ws7-p7-3_build-and-validation/records_x86_64.json` and `records_aarch64.json`:
  the same scenes' records compared member by member with the originals: on the x86-64
  workstation every member bitwise equal; on the aarch64 node every float member within a
  relative 1e-12, the cloud-derived ones differing in their last bits. Cited by `docs/data.md`.
- `handoff_0022_ws4-p4-3_training-chip-sets/blocks/close/close.json`: the training chip
  sets' chip count and listed files. Cited by `docs/data.md`.
- `handoff_0022_ws4-p4-3_training-chip-sets/blocks/close/layered_v2_train_128x128x64/dataset_metadata.json`:
  the training chip set's record: its index ranges of scenes (the record's `blocks`), chip
  ranges, counts by label, mode and layers, the chip-sampling rule (`cell_rule`), the seed, and
  each index range's class balance. Cited by `docs/data.md`.
