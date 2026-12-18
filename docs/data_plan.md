# Final training data plan and audit

Status 2026-12-18: NB-7b data audit, NB-8 training and NB-9 evaluation are complete. Final NB-7b run
(Kaggle `aigi-nb7b-audit` version 4): 163,892 crops measured, 193 groups excluded, 163,696 crops
left; block shares of the images seen A 0.35 / B 0.55 / C 0.10. See the
[Kaggle training and evaluation report](training_results.md) for metrics, evidence and limits.

## Steps

| # | Step | Where | State |
|---|---|---|---|
| 1 | Acquisition, gates D1-D12 | Part 1 | done: all blocking gates pass |
| 2 | Generate aligned pairs (block A recon, block C local edits) from 17.5K windows | NB-7, GPU | done: 14,947 A pairs + 2,497 C pairs |
| 3 | Final audit of the exact training crops; list broken ones | NB-7b, CPU | done |
| 4 | Fix calibration and evaluation fairness (D-44, D-45) | NB-9 side | done; evaluated in completed NB-9 run |
| 5 | Train with the audit exclusions applied | NB-8 | done: 4,687 / 4,687 steps |
| 6 | Evaluate selected model on T2 and final T3 report | NB-9 | done: 7,047 R-cal, 76,856 T2, 42,794 T3; look 3 / 3 |

## Training composition (D-42)

| Block | Content | Share of images seen | Times each image is seen (1.6M images) |
|---|---|---|---|
| A | DDA pairs (25K) + NB-7 reconstructions | 35 % | about 7 |
| B | single reals and fakes, 1,460 generators, JPEG history matched between classes | 55 % | about 11 |
| C | NB-7 local edits | 10 % | about 30 |

Real/fake is 50/50 by construction. Before D-42 the weights counted a pair as one image, so
block A would have taken 61 % of today's data. NB-7b reports the real figures.

## Final audit and evaluation findings

The final NB-9 evaluation confirms the earlier concerns: overall T3 AUC is 0.9739, while observed
FPR at the nominal 5% target is 15.2% and condition-matched T3 FPR is 26.7%. Metadata-only balanced
accuracy is 0.9455 on pooled T3. The result is promising for ranking, but the current threshold is
not suitable as a production cutoff. See [training_results.md](training_results.md) for the complete
analysis and raw artifacts.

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
