HV of the archive of policies sampled within 100k FEs on CRA_80 (EAs: their 100k archives); normalized per view by the combined non-dominated set of all entries, reference point 1.1. DRL seeds 42, 17, 92; checkpoint = latest saved within 300k training FEs.

### trade-off plane

| entry | n | HV mean ± std | per seed 42, 17, 92 | A12 / p vs NSGA-II | A12 vs NSGA-III | A12 vs MOEA/D | A12 vs Q-learning |
|---|---|---|---|---|---|---|---|
| freeze 10k | 3 | 0.765 ± 0.167 | 0.90 0.53 0.87 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| freeze 50k | 3 | 0.422 ± 0.155 | 0.20 0.51 0.55 | 0.60 / 0.692 | 0.60 | 0.67 | 0.67 |
| freeze 100k | 3 | 0.619 ± 0.132 | 0.80 0.56 0.50 | 0.87 / 0.077 | 0.87 | 1.00 | 1.00 |
| no freeze | 3 | 0.603 ± 0.068 | 0.69 0.59 0.53 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| Cohesion only | 3 | 0.153 ± 0.013 | 0.16 0.16 0.13 | 0.00 / 0.007 | 0.00 | 0.00 | 0.00 |
| split 50k+50k: freeze 10k + Cohesion only | 3 | 0.785 ± 0.133 | 0.89 0.60 0.86 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| split 50k+50k: freeze 50k + Cohesion only | 3 | 0.438 ± 0.166 | 0.20 0.57 0.54 | 0.67 / 0.469 | 0.67 | 0.67 | 0.67 |
| split 50k+50k: freeze 100k + Cohesion only | 3 | 0.615 ± 0.134 | 0.80 0.57 0.48 | 0.80 / 0.161 | 0.83 | 1.00 | 1.00 |
| split 50k+50k: no freeze + Cohesion only | 3 | 0.642 ± 0.049 | 0.71 0.63 0.59 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| MOEAD | 10 | 0.274 ± 0.029 | | | | | |
| NSGAIII | 10 | 0.476 ± 0.035 | | | | | |
| NSGAII | 10 | 0.490 ± 0.023 | | | | | |
| QLEARNING | 10 | 0.287 ± 0.020 | | | | | |

### all objectives

| entry | n | HV mean ± std | per seed 42, 17, 92 | A12 / p vs NSGA-II | A12 vs NSGA-III | A12 vs MOEA/D | A12 vs Q-learning |
|---|---|---|---|---|---|---|---|
| freeze 10k | 3 | 0.561 ± 0.138 | 0.70 0.37 0.62 | 0.67 / 0.469 | 0.67 | 1.00 | 1.00 |
| freeze 50k | 3 | 0.480 ± 0.091 | 0.36 0.50 0.58 | 0.53 / 0.937 | 0.60 | 1.00 | 1.00 |
| freeze 100k | 3 | 0.606 ± 0.077 | 0.71 0.53 0.58 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| no freeze | 3 | 0.492 ± 0.038 | 0.51 0.53 0.44 | 0.53 / 0.937 | 0.70 | 1.00 | 1.00 |
| Cohesion only | 3 | 0.341 ± 0.018 | 0.33 0.32 0.37 | 0.00 / 0.007 | 0.00 | 0.93 | 1.00 |
| split 50k+50k: freeze 10k + Cohesion only | 3 | 0.683 ± 0.092 | 0.76 0.55 0.74 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| split 50k+50k: freeze 50k + Cohesion only | 3 | 0.537 ± 0.121 | 0.37 0.61 0.64 | 0.67 / 0.469 | 0.67 | 1.00 | 1.00 |
| split 50k+50k: freeze 100k + Cohesion only | 3 | 0.631 ± 0.081 | 0.74 0.55 0.60 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| split 50k+50k: no freeze + Cohesion only | 3 | 0.632 ± 0.005 | 0.63 0.64 0.63 | 1.00 / 0.007 | 1.00 | 1.00 | 1.00 |
| MOEAD | 10 | 0.292 ± 0.032 | | | | | |
| NSGAIII | 10 | 0.471 ± 0.030 | | | | | |
| NSGAII | 10 | 0.490 ± 0.020 | | | | | |
| QLEARNING | 10 | 0.261 ± 0.015 | | | | | |
