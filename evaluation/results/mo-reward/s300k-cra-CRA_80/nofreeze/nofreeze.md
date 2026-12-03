# No-freeze study on CRA_80

Inference: each policy sampled within 100k FEs (splits: the budget divided between policies); EAs: their 100k archives. HV normalized per view by the combined non-dominated set of all entries in the table, reference point 1.1. DRL seeds 42, 17, 92. Checkpoints: no-freeze runs (except "early ckpt") use the final policy at 300.8k training FEs; freeze 10k used ac at 238k/296k/278k, Cohesion only at 282k/270k/272k, "early ckpt" at 128k/261k/152k (best saved).

## HV, trade-off plane

| entry | n | HV mean ± std | per seed 42, 17, 92 | A12 / p vs NSGA-II | A12 vs NSGA-III | A12 vs MOEA/D | A12 vs Q-learning |
|---|---|---|---|---|---|---|---|
| freeze 10k 0.5/0.5 | 3 | 0.751 ± 0.164 | 0.88 0.52 0.85 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| no freeze 0.5/0.5 (early ckpt) | 3 | 0.592 ± 0.067 | 0.68 0.58 0.52 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| no freeze 0.5/0.5 | 3 | 0.777 ± 0.115 | 0.86 0.61 0.86 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| no freeze 0.9/0.1 | 3 | 0.172 ± 0.036 | 0.13 0.16 0.22 | 0.00 / 0.007 | 0.00 | 0.03 | 0.00 |
| no freeze 0.1/0.9 | 3 | 0.333 ± 0.195 | 0.61 0.22 0.17 | 0.33 / 0.469 | 0.33 | 0.37 | 0.33 |
| Cohesion only | 3 | 0.152 ± 0.013 | 0.16 0.16 0.13 | 0.00 / 0.007 | 0.00 | 0.00 | 0.00 |
| split 50k+50k: freeze 10k 0.5/0.5 + Cohesion only | 3 | 0.772 ± 0.131 | 0.88 0.59 0.85 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| split 50k+50k: no freeze 0.5/0.5 + Cohesion only | 3 | 0.805 ± 0.097 | 0.88 0.67 0.87 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| split 50k+50k: no freeze 0.9/0.1 + 0.1/0.9 | 3 | 0.451 ± 0.146 | 0.66 0.34 0.35 | 0.33 / 0.469 | 0.33 | 1.00 | 1.00 |
| split 3x33k: no freeze 0.9/0.1 + 0.5/0.5 + 0.1/0.9 | 3 | 0.832 ± 0.099 | 0.92 0.69 0.88 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| MOEAD | 10 | 0.269 ± 0.028 | | | | | |
| NSGAIII | 10 | 0.468 ± 0.035 | | | | | |
| NSGAII | 10 | 0.481 ± 0.023 | | | | | |
| QLEARNING | 10 | 0.282 ± 0.020 | | | | | |

## HV, all objectives

| entry | n | HV mean ± std | per seed 42, 17, 92 | A12 / p vs NSGA-II | A12 vs NSGA-III | A12 vs MOEA/D | A12 vs Q-learning |
|---|---|---|---|---|---|---|---|
| freeze 10k 0.5/0.5 | 3 | 0.569 ± 0.140 | 0.70 0.38 0.63 | 0.67 / 0.469 | 0.67 | 1.00 | 1.00 |
| no freeze 0.5/0.5 (early ckpt) | 3 | 0.495 ± 0.039 | 0.51 0.53 0.44 | 0.63 / 0.573 | 0.73 | 1.00 | 1.00 |
| no freeze 0.5/0.5 | 3 | 0.654 ± 0.055 | 0.69 0.58 0.69 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| no freeze 0.9/0.1 | 3 | 0.329 ± 0.055 | 0.26 0.33 0.40 | 0.00 / 0.007 | 0.00 | 0.70 | 0.87 |
| no freeze 0.1/0.9 | 3 | 0.241 ± 0.092 | 0.37 0.18 0.17 | 0.00 / 0.007 | 0.00 | 0.33 | 0.33 |
| Cohesion only | 3 | 0.342 ± 0.017 | 0.33 0.33 0.37 | 0.00 / 0.007 | 0.00 | 0.93 | 1.00 |
| split 50k+50k: freeze 10k 0.5/0.5 + Cohesion only | 3 | 0.687 ± 0.091 | 0.76 0.56 0.74 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| split 50k+50k: no freeze 0.5/0.5 + Cohesion only | 3 | 0.747 ± 0.050 | 0.77 0.68 0.79 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| split 50k+50k: no freeze 0.9/0.1 + 0.1/0.9 | 3 | 0.481 ± 0.033 | 0.51 0.44 0.50 | 0.50 / 1.000 | 0.63 | 1.00 | 1.00 |
| split 3x33k: no freeze 0.9/0.1 + 0.5/0.5 + 0.1/0.9 | 3 | 0.739 ± 0.038 | 0.74 0.69 0.79 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| MOEAD | 10 | 0.290 ± 0.032 | | | | | |
| NSGAIII | 10 | 0.470 ± 0.029 | | | | | |
| NSGAII | 10 | 0.488 ± 0.020 | | | | | |
| QLEARNING | 10 | 0.261 ± 0.015 | | | | | |

## Sampled extremes (100k FEs per policy), mean over seeds

| policy | max Cohesion | min Coupling | archive size |
|---|---|---|---|
| freeze 10k 0.5/0.5 | 31.98 | 3.3 | 94.7 |
| no freeze 0.5/0.5 (early ckpt) | 23.11 | 14.9 | 37.3 |
| no freeze 0.5/0.5 | 29.34 | 12.0 | 63.3 |
| no freeze 0.9/0.1 | 39.00 | 103.8 | 4.3 |
| no freeze 0.1/0.9 | 8.28 | 0.6 | 41.3 |
| Cohesion only | 39.00 | 106.2 | 1.7 |

## Training: episode gains and reward scales over the last 30k training FEs (270k–300.8k)

Gain = objective improvement from episode start to end (Coupling end ≈ 147 − gain). Implicit exchange rate = σ_Coupling/σ_Cohesion: Coupling units one Cohesion unit is worth at w = 0.5/0.5.

| weights (Cohesion/Coupling) | Cohesion gain per seed 42, 17, 92 | mean | Coupling gain per seed | mean | σ_Coh / σ_Coup (mean) | σ_Coup/σ_Coh × w_Coh/w_Coup |
|---|---|---|---|---|---|---|
| 0.9/0.1 | 29.8 31.1 17.7 | 26.2 | 29.8 31.0 18.2 | 26.3 | 5.16 / 8.9 | 15.4 |
| 0.5/0.5 | 27.0 18.4 24.9 | 23.4 | 111.4 106.6 99.3 | 105.8 | 4.53 / 22.4 | 4.9 |
| 0.1/0.9 | 15.1 1.4 0.6 | 5.7 | 141.7 142.6 146.3 | 143.5 | 1.30 / 26.0 | 2.2 |
| 0.5/0.5 freeze 10k | 2.6 8.7 35.5 | 15.6 | 123.4 116.1 40.4 | 93.3 | 0.89 / 9.4 | 10.6 |
