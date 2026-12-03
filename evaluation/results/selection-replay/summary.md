# Replay of the validation-HV selection rule on the rq1a runs (2026-12-03)

Runs: rq1a-{cra,sp}-n20-p5-{sage,gatv2,transformer}-rnn, 10 seeds each. They trained on the **server
reward** (raw equal-weight Cohesion − Coupling on CRA), before per-objective reward scaling existed.
Script: `rq1a_replay.py`; per-run results: `rq1a_replay2.json`.

**Rule tested:** per validation phase, the mean over validation instances of HV (normalized by the
non-dominated union of the run's phases so far, reference 1.1, recomputed every phase). A new best needs a
0.1% margin; stop when the best phase is at least 5 phases old and FE ≥ 100k. **Old pick:** best validation return.

| case | HV view | same pick as old | median pick FE | best primary vs old (better/worse) | stops early |
|---|---|---|---|---|---|
| CRA | all objectives | 0/30 | 20k | 0/30 (median −142.5 CRA-Index) | 30/30 |
| CRA | trade-off plane | 1/30 | 40k | 0/29 (median −75.0) | 30/30 |
| CRA | primary + length | 2/30 | 250k | 12/16 (median −0.02) | 12/30 |
| SP | all objectives | 6/30 | 170k | 17/7 | 18/30 |
| SP | trade-off plane | 9/30 | 200k | 18/3 | 20/30 |
| SP | primary + length | 5/30 | 210k | 17/8 | 13/30 |

The old pick's median was 260k (CRA) and 180k (SP). The runs ended at a median of 360k (CRA) and 280k (SP).

**Why the CRA picks are early:** server-reward training drives Coupling to 0 and lets Cohesion collapse.
For example, on validation instance n72 (seed 23, gatv2), Cohesion was at most 1.1 at 240k FEs but 5.6 at
20k FEs. Normalizing per objective makes Cohesion's small range count as much as Coupling's, so early
policies win HV by covering the Cohesion end. This is not random noise and not caused by length: the
trade-off plane picks early too. On SP all views behave similarly to the validation return.
