# Evaluation (aigi-nb8-train/aigi-train-dinov3l-lora) incl. T3

## Target FPR 5%

Global threshold -1.9525; Mondrian groups 22, pooled fallback for 19.
14 of the groups are calibrated on re-saved copies of R-cal reals (approximate, no formal guarantee).
Coverage check (R-cal splits): worst-condition FPR global 0.566, Mondrian 0.566.

| set | AUC | AP | TPR | FPR | bAcc | worst-cond FPR (global) | worst-cond FPR (Mondrian) |
|---|---|---|---|---|---|---|---|
| t2 | 0.9874 | 0.9909 | 0.916 | 0.035 | 0.941 | 1.0 | 1.0 |
| t3 | 0.9739 | 0.9877 | 0.959 | 0.152 | 0.904 | 0.38 | 0.419 |

t2 weakest generators: gpt4o 0.53, gpt-image-1 0.68, flux-kera 0.73, minimax 0.75, flux-kontext 0.80
t3 weakest generators: sora-2 0.86, reddit 0.89, gpt-image-2 0.92, gpt-image-1.5 0.93, recraft-v3 0.93

## Target FPR 1%

Global threshold -0.3332; Mondrian groups 20, pooled fallback for 21.
15 of the groups are calibrated on re-saved copies of R-cal reals (approximate, no formal guarantee).
Coverage check (R-cal splits): worst-condition FPR global 0.124, Mondrian 0.124.

| set | AUC | AP | TPR | FPR | bAcc | worst-cond FPR (global) | worst-cond FPR (Mondrian) |
|---|---|---|---|---|---|---|---|
| t2 | 0.9874 | 0.9909 | 0.850 | 0.009 | 0.920 | 0.333 | 0.333 |
| t3 | 0.9739 | 0.9877 | 0.891 | 0.058 | 0.916 | 0.168 | 0.189 |

t2 weakest generators: gpt4o 0.25, gpt-image-1 0.43, flux-kera 0.55, minimax 0.58, flux-kontext 0.68
t3 weakest generators: reddit 0.67, sora-2 0.71, gpt-image-2 0.79, recraft-v3 0.82, frames-23-1-25 0.83

Temperature (fit on T2): T=1.050, bias=2.345
