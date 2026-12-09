# Final data plan (before training)

Status 2026-12-08: the training data is audited and ready. Final NB-7b run (Kaggle `aigi-nb7b-audit`
version 4): 163,892 crops measured, 193 groups excluded, 163,696 crops left; block shares of the
images seen A 0.35 / B 0.55 / C 0.10.

## Steps

| # | Step | Where | State |
|---|---|---|---|
| 1 | Acquisition, gates D1-D12 | Part 1 | done: all blocking gates pass |
| 2 | Generate aligned pairs (block A recon, block C local edits) from 17.5K windows | NB-7, GPU | done: 14,947 A pairs + 2,497 C pairs |
| 3 | Final audit of the exact training crops; list broken ones | NB-7b, CPU | done |
| 4 | Fix calibration and evaluation fairness (D-44, D-45) | NB-9 side | done in code; NB-9 still to run |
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
| OpenFake's `tiny-random-sana` (randomly initialised test model) is pure static: 186 crops | the model learns "static = fake" | fixed: excluded with 7 other groups (D-43); none in the eval sets |
| Only 15 % of T2 and 19 % of T3 images had calibration reals of the same format/quality/size; calibration is almost all JPEG 70-85, many test images are JPEG 95+ or lossless | false-positive rate at the chosen threshold was not guaranteed on those images | D-44: NB-9 calibrates the missing conditions on re-saved copies (QF 90/96, PNG) of R-cal reals. Approximate: a copy was compressed before, and size bands R-cal lacks stay on the pooled threshold |
| Metadata alone (mostly image size) separates real from fake in T2 (0.99-1.00) | a good T2 score can partly come from size cues; T2 selects the model | D-45: report and select on the condition-matched T2 subset too |
| Matched subsets are small (T2 about 800 per class; aigi-now and CommunityAI have none) | those two sets cannot be matched at all | treat their scores as upper bounds |
| Block A compression probe 0.64 on stored crops (by design only half the NB-7/DDA fakes get the reals' JPEG history) | 0.54 after augmentation; every block and probe is at most 0.58 after augmentation | none |

## Not in this data

B-Free (disabled; re-enabling means re-running Part 1). Video frames, face swaps, and inpainting
other than the NB-7 local edits are not covered.
