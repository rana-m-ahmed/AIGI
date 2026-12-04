# Data contracts

## Item (source → worker)

```python
{"key": str,               # globally unique, stable: "<source>:<file basename>:<row>" | "oi:<id>" | "dda:<stem>" …
 "kind": "single"|"pair"|"window"|"original"|"survey"|"fetch_error",
 "raw": bytes,             # single/window/original/survey
 "raw_real": bytes, "raw_fake": bytes,   # pair
 "error": str,             # fetch_error only -> dropped with this reason
 "meta": {source, path, row, label, block, role, stratum, gen, family, base, vae, prompt_key,
          pair_id?, paired_qf?, paired_sub?, already_aligned?, mask_box?[x,y,w,h], origbg?,
          social_reencode?, reencode_q?, seen_family?}}
```

## Result (worker → writer)
`Result(key, status ok|drop|error, reason, outputs[Output(name, data, ext, meta)], image_hashes[{member, phash:int, sha}], item_meta, ms)`

Output names: `c<i>` (single crop), `c<i>.real` / `c<i>.fake` (pair), `win` (window), `orig` (evaluation original).
Tar member name = `<item_key>.<output name>.<ext>`.

## Manifest row (one per stored file) — key columns

| Column | Meaning |
|---|---|
| sample, shard, shard_dir (NB-6), dataset (NB-6) | tar member, shard file, location |
| item_key, group_id, member | item; group = pair_id or item key; single/real/fake |
| label, block, role, stratum, source, gen, family, base, vae | provenance/role |
| crop_box [x,y,s,s], lap_var, control | crop placement; control=True → random-placement probe crop, never train |
| window_box, crop_in_window | windows only (Part 2 input) |
| fmt, lossless, qf, subsampling, orig_w, orig_h, had_icc, exif_rotated, bytes_len | source decode info (pairs: real_*/fake_* prefixes) |
| applied_qf, applied_sub | JPEG matching applied to this file (None = untouched) |
| scale_target, scale_factor | label-independent scaling |
| border_trim, vis_wm, vis_wm_score, inv_wm | gate records |
| phash (hex), pixel_sha | whole normalized image (pre-transform) |
| out_sha, nbytes | sha256 of stored bytes |
| derived, derived_q, seen_family | evaluation extras |
| code_version, prompt_key | reproducibility, leakage checks |

Drops parquet: `item_key, reason, match, source, label, stratum, gen, traceback`.

## Roles and strata

| role | strata (pattern `<block>-<label|kind>-<source>`) | NB-6 treatment |
|---|---|---|
| train | B-fake-{openfake,civitai,cf,genimage}, B-real-{laion,cf,openimages,wikiart}, A-pair-dda, C-pair-bfree | dedup, trim to quota, gates |
| gen-input | A-win-{laion,openimages}, C-win-openimages | trimmed to quota; input to Part 2 |
| rcal | R-real-{laion,vision,wikiart}, R-social-openimages | evaluation side (wins dedup) |
| t2 | T2-{fake,real}-{openfake,laion,evalgen,aigi-now} | evaluation |
| t3 | T3-{fake,real}-{openfake,reddit,aigibench-*,chameleon,…} | evaluation; one-time report |

Quotas: `jobs._quotas(spec)` (NB-6) from `spec.SPEC[...]["quota"]`.

## Plan (aigi-plan-v1)

```
plan.json            {config, spec, bench, dda, bfree, costs, watermark, t3_gens, code_version, created}
family_table.csv     source, gen, n_indexed, family, base, vae, role(train|t2|t3|excluded), needs_review, reviewed, note
family_table_DRAFT.csv / family_table_REVIEWED_partial.csv
plans/<name>.parquet path, rg, row(file-level), rg_bytes, gen, label, sha, prompt_key, date, role, family, base, vae …
                     names: openfake_{B_fake,civitai_fake,B_real,A_win,R_real,T2_real,T2_fake,T3_fake,T3_real,T3_reddit},
                     cf_{B_fake,B_real,R_real}, openimages_{B_real,A_win,C_win,R_social}, wikiart_{B_real,R_real},
                     genimage_B_fake, bfree_C_pair
eval_prompt_keys.parquet, idx_*.parquet, openimages_ids.parquet, watermark_model_v1.pt
```

## NB-6 outputs (aigi-manifest-v1)
`train_index.parquet` (Part 2/3 input: sample, dataset, shard_rel, label, block, role, stratum, source, gen,
family, group_id, member, crop_box, window_box, crop_in_window, applied_qf, scale_factor, pixel_sha, out_sha),
`eval_index.parquet`, `train_manifest.parquet`, `eval_manifest.parquet`, `merge_drops.parquet`,
`gates.json`, `REPORT.md`, `contact_sheets/*.png`, `family_table.csv`.
Resolve a file: `/kaggle/input/<dataset>/<shard_rel>` → tar → member `sample`.
