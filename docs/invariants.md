# Invariants (do not break)

Each has a test; breaking one silently biases the training data.

| # | Invariant | Where enforced | Test |
|---|---|---|---|
| I1 | No transform/gate/random draw depends on the label. JPEG matching applies to fakes because reals already carry JPEG history; the *draw* (rng_for key) is label-free. One class-aware selection exists, to remove a shortcut: NB-6 `merge.match_history` (D-41). | process.py, transforms.py | test_core::test_scale_label_independent…, test_shortcuts |
| I2 | Transform order: decode → gates → JPEG match (native res) → scale → crop. Reversing JPEG/scale gives fakes a fresh grid reals lose. | process._single/_pair | test_shortcuts |
| I3 | Crop offsets are multiples of 8 (16 for windows) in the ORIGINAL JPEG grid: border trims are rounded up to `grid_align` (16) and EXIF-transposed JPEGs are re-cropped by `exif_grid_offset`, so grid phase is equal across classes. | transforms.place_crops, gates.trim_borders, gates.decode_normalize | test_core, test_v23 |
| I4 | Pairs: identical geometry, trims, scale target, crop boxes; either member fails → pair dropped; members never dedup each other. | process._pair, writer.add, merge.global_dedup | test_pipeline::test_pairs…, test_sources::test_global_dedup… |
| I5 | Evaluation images are never transformed (bytes stored as-is) and always win dedup. | process._original, merge.global_dedup | test_sources |
| I6 | T3 generators and T2 families never in training (matched on normalised names, Civitai base/alt names included; partial overlaps go to review); T2/T3 prompts AND T2-real/R-cal captions excluded from training fakes (reals are split before fakes are planned); D7 fails if an eval set is missing. | planning.t3_match/family_table, jobs.nb0_plan, nb6 D7 | e2e D7, test_v23, test_train |
| I7 | Only the main-process writer writes output; commit unit = shard; renames happen before the resume-log append; a batch's rows/drops are buffered until `end_batch`, so a crash mid-batch leaves nothing of it. | writer.py | test_pipeline::test_deterministic_and_resume_identical, test_v23 |
| I8 | Same item key ⇒ same output bytes. | rng_for everywhere | same |
| I9 | HF files opened random-access (`cache_type="none"`), never `block_size=0`. | env.hf_open_kw | test_v2::test_hf_open_kwargs_are_seekable |
| I10 | Thresholds only in config.py; sources/quotas only in spec.py; the plan freezes both for NB-1..NB-6. | load_plan | — |
| I11 | Writer-level caps are safety nets only; fair (generator round-robin) trimming happens in NB-6. | jobs._run_jobs, merge.trim_to_quota | test_sources::test_trim… |
| I12 | Cross-session resume reuses previous output only if same plan_id AND incomplete. | jobs._seed_from_previous | test_v2 |
