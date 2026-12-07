# Final data plan (before training)

Status 2026-12-08. Numbers are from `aigi-manifest-v1` (code b35b003) metadata and its contact
sheets; NB-7b (`dataaudit.py`) measures the pixels and replaces the projections below.

## Steps

| # | Step | Where | State |
|---|---|---|---|
| 1 | Acquisition, gates D1-D12 | Part 1 | done: all blocking gates pass |
| 2 | Generate aligned pairs (block A recon, block C local edits) from 17.5K windows | NB-7, GPU | running |
| 3 | Final audit of the exact training crops; list broken ones | NB-7b, CPU | starts after NB-7 |
| 4 | Fix calibration and evaluation fairness (below) | NB-9 side | open, before NB-9 |
| 5 | Train with the audit exclusions applied | NB-8 | after 3 |

## Training composition (D-42)

| Block | Content | Share of images seen | Times each image is seen (1.6M images) |
|---|---|---|---|
| A | DDA pairs (25K) + NB-7 reconstructions | 35 % | about 7 |
| B | single reals and fakes, 1,460 generators, JPEG history matched between classes | 55 % | about 11 |
| C | NB-7 local edits | 10 % | about 30 |

Real/fake is 50/50 by construction. Before D-42 the weights counted a pair as one image, so
block A would have taken 61 % of today's data. NB-7b reports the real figures.

## Audit findings so far

| Finding | Effect | Action |
|---|---|---|
| Some OpenFake fake crops are pure static (about 4 of 100 on one contact sheet) | the model learns "static = fake" | NB-7b measures every crop, excludes the group, NB-8 applies it (D-43) |
| Only 15 % of T2 and 19 % of T3 images have calibration reals of the same format/quality/size; calibration is almost all JPEG 70-85, many test images are JPEG 95+ or lossless | false-positive rate at the chosen threshold is not guaranteed on those images | add calibration variants of R-cal reals (QF 95, lossless) before NB-9 |
| Metadata alone (mostly image size) separates real from fake in T2 (0.99-1.00) | a good T2 score can partly come from size cues; T2 selects the model | report and select on condition-matched subsets too |
| Matched subsets are small (T2 about 800 per class; aigi-now and CommunityAI have none) | those two sets cannot be matched at all | treat their scores as upper bounds |
| Block A compression probe 0.73 on stored crops | possibly the decoder's own trace, possibly a shortcut | NB-7b repeats it on augmented crops |

## Not in this data

B-Free (disabled; re-enabling means re-running Part 1). Video frames, face swaps, and inpainting
other than the NB-7 local edits are not covered.
