# Handoff: multi-objective reward settings for DRL (feasibility runs)

You are implementing this on a newer version of the code than the one where it was planned.
File names, line numbers and identifiers below come from the older version; find their current
equivalents by searching for the names given before changing anything. If something described
here no longer exists or works differently, follow the intent and note the difference in your
final report.

## Goal

Make the DRL agent able to optimize more than one direction in objective space, so its final
solution sets spread along the trade-off between the separate objectives (CRA: Cohesion vs.
Coupling vs. SolutionLength), not only along the single scalar it is rewarded for now.

This task is the cheap feasibility step:
- The Java server exposes the objective vector. It keeps its scalar reward unchanged.
- An opt-in reward transform on the Python side replaces that reward with a scalarization of
  per-objective improvements. Each objective is normalized by its own running scale, per model.
- An experiment script trains one policy per scalarization. Their final sets are merged and
  compared by hypervolume (HV) against NSGAII.

The design follows SB3's `VecNormalize` and MO-Gymnasium's `MONormalizeReward` + `LinearReward`:
the environment returns raw values, and normalization and scalarization are opt-in steps in the
learner. Preference-conditioned training (one policy taking the weight vector as input) is a
possible follow-up and **not** part of this task, but the design must not block it (see the end).

## Why (evidence)

All HV values are normalized by the ideal and nadir point of the combined non-dominated set of
the compared sets, with reference point 1.1 in every objective. All objectives are minimized;
maximized ones are stored negated.

- **CRA_80, separate objectives.** Objectives (−Cohesion, Coupling, SolutionLength), 3 DRL seeds
  (rq2tune e4-norm) vs 3 NSGAII runs:
  - Mean HV: DRL 0.267, NSGAII 0.707.
  - No NSGAII point is dominated by a DRL point.
  - DRL reaches Cohesion of at most about 7; NSGAII reaches 26.
- **CRA_80, CRA-Index view.** The same sets with Cohesion and Coupling combined into the
  CRA-Index (Cohesion − Coupling), objectives (−CRA, SolutionLength):
  - Mean HV: DRL 1.078, NSGAII 0.807.
  - DRL dominates NSGAII's entire merged front.
- **Interpretation.** DRL is good at the scalar it is rewarded for and at covering solution
  lengths. But it never trades Coupling for Cohesion, so it misses the region of the separate
  objectives where the EA's HV comes from. More sampling or entropy only adds noise around that
  single direction.
- **Sprint planning** (5 stakeholders, 119 items) looks the same. The reward is the sum of the
  two deviation objectives, and Q-learning's front dominates DRL's on the separate objectives.
- **SLB** (model_fifty_stacks) has a single objective besides length, so it is not a target here.

## Why normalize per objective, and why not with the `*Norm` formulas

The raw objectives change on very different scales. The mean absolute change per single feature
move, Coupling ÷ Cohesion, measured on states visited by hill-climbing:

| Model | Raw ratio |
|---|---|
| CRA_18 | 1.6 |
| CRA_35 | 3.8 |
| CRA_80 | 7.2 |
| CRA_160 | 13.4 |

Consequences:

- **Weights on raw values mostly reward Coupling.** A uniformly chosen weight vector rewards
  mainly Coupling, and Cohesion-driven behaviour is almost never trained.
- **No single fixed weight works across models.** The ratio grows with model size.
- **Return scale depends on w.** It distorts the value targets and the PPO advantages.

`FitnessCalculator.calculateCohesionNorm` and `calculateCouplingNorm` do not fix this. They lie
in [0, 1] on these models but don't use that range:

- **CohesionNorm reaches only about 0.26–0.44.** With one class per feature (fixed by
  `adaptInputModel`), at most half the classes can hold two or more features. The average still
  divides by all N classes.
- **CouplingNorm stays at about 0.003–0.07, shrinking with model size.** It divides by
  m·(N−m), while each method depends on only about 3–4 features, so it measures the density of a
  sparse graph.
- **The ratio reverses rather than balances.** Coupling ÷ Cohesion becomes about 0.04–0.06.
  Maximizing CohesionNorm − CouplingNorm on CRA_80 left raw Coupling at 117, against 147 for the
  input model and about 21 when maximizing the raw CRA-Index.
- **Smaller defects:**
  - CohesionNorm can exceed 1 when methods depend on each other: directed counts are divided by
    undirected pairs.
  - CouplingNorm drops method→method dependencies into classes with at most one method.
- **The commented-out alternative is no better.** That version (intra ÷ all, inter ÷ all) always
  sums to 1, so there is no trade-off.

So keep the **raw** objectives and normalize statistically. Divide each objective's per-step
improvement by the running std of its discounted return, kept per model. The scale keeps updating
during training (decision of 2026-12-02, see "Freezing the scales" below); freezing after a step count
stays available.

## First: find out what the reward is in the current code

**Where the reward came from in the old code.**
- It came from `fitnessAggregator` in `momot-rl-env-api/examples/org.learnapi/src/learnapi/UseCase.java`.
  It is set per case in both `createEnvConfig` and `fromId`.
- It is passed into the environment through `MomotUtil.initSOEnv` and `SOEnvironment`.
- `SOEnvironment.determineRewardByFitnessFunction` returns −(f(s′) − f(s)), where f is the
  aggregated fitness. Fitness changes count only if both states are feasible, and a
  constraint-violation term is added otherwise.
- For CRA, f was `objectiveVals[0]` of a fitness function
  (`SOArchitectureSearch.createFitnessFunction`) with only the objectives CRA-Index and
  SolutionLength.

**Why your version differs.** The solution files of the recent runs (`nn-solutions_final.txt`,
written by `writeSolutions` in `MultiModelVecEnvironment`) hold three values per solution:
−Cohesion, Coupling and SolutionLength, the same as the EA files.

Before you change anything, establish and write down in your report:

1. Which objectives the CRA and sprint planning fitness functions compute, in which order and in
   which sign.
2. Which of them, and which combination, the reward is computed from, and whether it is a
   per-step difference of the aggregated fitness or something else.
3. Whether Cohesion and Coupling are raw sums (`calculateCohesion`, `calculateCoupling`) or the
   `*Norm` variants. The stored values range over about 0–26 for Cohesion and 0–160 for Coupling
   on CRA_80, which suggests raw sums. If the `*Norm` variants are used, report it: the
   measurements above assume raw sums.

## What to implement

### 1. Java: expose the objectives (small change, reward unchanged)

**The fitness function.** It must compute every objective a reward setting may name, even if the
default reward doesn't use it. For CRA that means Cohesion and Coupling separately, not only
their difference. Keep the default `fitnessAggregator` so existing runs reproduce unchanged.

**Reset and step info.** In `MultiModelVecEnvironment`, add the current objective vector to the
info object of every reset and every successful step:
- On reset, the info built in the reset path next to `"model"` and `"horizon"`.
- On a step, the info in `stepEnv` next to `"model"`.
- Use the objectives in the same minimized form and order as `nn-solutions_final.txt`, e.g.
  `info.put("objectives", new JSONArray(state.getObjectives()))`.
- For sprint planning, also add the aggregated constraint violation, e.g. `"constraint"`.
- Failed transformations need no objectives; Python skips them.

**The handshake.** Send the objective names once with it, next to `"names"` and `"horizons"`
(e.g. `"objective_names"`). Python can then resolve names instead of relying on index order.

Do **not** add normalization, weights or scalarization in Java. The scalar reward stays as it
is: it remains the default reward and keeps old runs comparable.

### 2. Python: opt-in reward transform

**What already exists in the old code.**
- `drl/env/batched_env.py` `decode_step_result` already stores the step info per env in
  `env.step_infos[env_index]`. Reset info arrives via `store_reset_observations`; check that the
  objectives are kept there as well.
- `drl/main/reward_norm.py` has `RewardNormalizer`. It keeps a running return std per model, a
  pooled scale until a model's first finished episode, `rew_norm_freeze_after`, and clipping.
  This is VecNormalize's scheme.
- `drl/main/rollout.py` `RolloutCollector.record_transition` calls
  `self.reward_norm.normalize(i, model, rew)` (line 388).
- `_advance_env` logs the raw reward. This is VecNormalize's `get_original_reward`.
- `reset_return(i)` is called when an env's episode ends.

**Add `ObjectiveReward`** in `reward_norm.py`, built the same way as `RewardNormalizer`:

- **State per env:**
  - the previous objective vector, set from the reset info;
  - the discounted return per objective (shape `num_envs × K`), reset at episode end.
- **State per model × objective:**
  - a `RunningMeanStd` of that return;
  - the same pooled warm-up as `RewardNormalizer`;
  - the same `freeze_after` count.
- **On each valid step:**
  1. Compute the improvement `delta = prev − cur`, in minimized form, so improvements are
     positive. Then set `prev = cur`.
  2. Update the returns, and the statistics unless frozen.
  3. Divide each component by its own std.
  4. Scalarize, then clip at `reward_clip`.
- **Scalarizations:**
  - `sum`: r = Σ wₖ·r̂ₖ.
  - `tcheby`: keep the normalized gain accumulated so far in the episode, Gₖ. Define
    g = maxₖ wₖ·(zₖ − Gₖ) for a fixed reference z, and use r = g(s) − g(s′). The weighted sum
    only reaches convex parts of a front, which discrete fronts rarely are; Tchebycheff reaches
    the rest. Choose z and write down why.
- **Sprint planning constraints:**
  - Apply the same gating as Java: count objective changes only if the state is feasible before
    and after the step.
  - Add the constraint term −(c′ − c) unweighted, scaled by its own running std as one more
    component.
  - If that turns out awkward, add Java's constraint part instead and say so.
- **SolutionLength:** leave it out of the reward. It changes by +1 every step, and the archive
  covers length anyway.

**Wire it in.**
- In `record_transition`, use `ObjectiveReward` when enabled and `RewardNormalizer` otherwise.
  Never both: normalizing the scalarized reward again would make its scale depend on w.
- Call its episode-end method wherever `reset_return` is called.
- Invalid steps already return early, so `prev` stays correct.
- Construct it in `ppo.py` next to `RewardNormalizer`.

**Hyperparameters.** Add them in `drl/main/hyperparams.py`, set through the existing
`--hyperparams key=value ...` mechanism (`main.py` and `train_agent.sh --hyperparams`). No new
flags and no config files.
- `reward_objectives`: objective names. Empty means off, the default.
- `reward_weights`: one per objective. A single objective name with weight 1 gives the
  single-objective settings.
- `reward_scalarization`: `sum` or `tcheby`.
- Reuse `rew_norm_freeze_after` and `reward_clip`.
- ~~Use a positive freeze count in the experiments.~~ Superseded on 2026-12-02: the default is no
  freeze (`rew_norm_freeze_after=-1`); see "Freezing the scales" below.
- These values land in the run's saved arguments (`run_args.json` in the old code), so the
  analysis can tell runs apart. Check that they do.

**What else consumes the reward.**
- Episode statistics, early stopping on mean return, and selection by validation reward
  (`--select-on val`) must stay comparable across a run.
- With fixed weights, use the scalarized but un-normalized reward with the same weights for
  them.
- Log the per-model, per-objective scales to wandb. Their ratio is the direct check that the
  balancing works.

**Tests.** Add unit tests next to the existing `RewardNormalizer` tests:
- improvements have the right sign for each objective;
- each component ends up with unit scale after warm-up;
- freezing stops the updates;
- `prev` and the returns reset at episode end;
- invalid steps leave the state unchanged;
- with the feature off, rewards are bit-identical to the current path.

### 3. Experiment script

Add a script under `experiments/` that trains one policy per reward setting:
- **Instances:** CRA_80, then the sprint planning instance.
- **Hyperparameters:** the e4-norm settings of the `rq2tune` runs.
- **Suggested settings for CRA:**
  - current reward (feature off);
  - Cohesion only;
  - Coupling only;
  - two or three weightings between Cohesion and Coupling, for both `sum` and `tcheby`.
- **Training budget per setting:** must be a parameter.
  - Default: the full budget of the earlier runs (about 100k fitness evaluations) per setting.
    This answers whether DRL can reach the EA's region at all.
  - The alternative: split one budget across the settings, which keeps the comparison with
    NSGAII matched in fitness evaluations.
  - The user has not decided yet, so state in the script and the report which one is the default.

### 4. Evaluation

Make the HV comparison able to merge the final sets of all reward settings of one seed into one
set, and compare that against the EA runs. In the old checkout this was
`evaluation/scripts/compare_hv_algorithms.py`. It may not exist on your machine; reimplement
these rules if needed:

- **EA and Q-learning:**
  - Path: `<ea-root>/<instance>/{population,qlearning}/<config>/run_<n>.csv`.
  - Skip `#` lines. The columns after `generation,nfe,elapsed_ms` are the objectives.
  - The final set is the rows with the highest `nfe`.
- **DRL:** `<nn-root>/<case>/<experiment>/<seed>-<timestamp>/nn-solutions_final.txt`, last block.
- **Length-0 points:** drop them from every set. They are the unchanged input model; DRL never
  reports it, the EA files do.
- **HV:** per instance, normalize by the ideal and nadir of the combined non-dominated set of all
  compared sets (option: by min and max of all points). Reference point 1.1; HV with pymoo.
- **Statistics:** report the mean, std and median HV per setting, plus Vargha-Delaney A12 and the
  two-sided Mann-Whitney U p-value against the best setting.
- **CRA-Index view:** also report HV with objectives −CRA (stored column 0 + column 1) and length,
  so the gain on the separate objectives can be weighed against any loss on the CRA-Index.

## Follow-up this design must allow (not part of this task)

Preference-conditioned training:
- Draw w per episode (e.g. Dirichlet(1)) at reset, and store it per step in the rollout buffers.
- Feed it to the policy as part of the global context.
- At inference, sweep a grid of w.

Requirements on this task's design:
- `ObjectiveReward` must take w per env, set at episode start.
- Its normalization must not depend on w.
- With w per episode, returns are not comparable between episodes. Selection would then use the
  HV of the validation archive or the mean return over a fixed weight grid.

### Decided for later: selection and early stopping with reward settings

Held-out (validation, test) models have no reward scales: those are measured on training models
only, and raw scalarized returns are meaningless across objectives (with raw values, 0.5/0.5 is
mostly a Coupling score). When validation is used together with a reward setting, the metric for
picking the best checkpoint and for early stopping is the **HV of the validation archive per model**
(normalized by ideal and nadir, then averaged over the validation models), not a return.
- It needs no reward scales and measures what the work is after: the front, not a scalar.
- It is the metric MORL frameworks use (MORL-Baselines on MO-Gymnasium: hypervolume, sparsity,
  expected utility from raw objective vectors). SB3 sidesteps the question only because it evaluates
  single-objective raw returns (`EvalCallback` with `VecNormalize(norm_reward=False)`).
- It is also what the preference-conditioned follow-up needs, since returns under different w
  cannot be compared.
- The alternative kept in reserve: extend the existing per-model scale frozen in the first validation
  phase (`run_validation`, `eval_macro_return`) to each objective and score the weighted sum.
Not implemented in the feasibility step: the single-instance runs have no validation.

## Rules of this project

- Extend `train_agent.sh` and `main.py` with flags; research questions live only in
  `experiments/` scripts that the user runs by hand. No YAML or config framework.
- Never run seeds or settings in parallel; each run gets all resources, so runtimes stay
  comparable. Do not launch the long training runs yourself; give the user the commands.
- One fitness evaluation (FE) is one step that returns a successor state; failed
  transformations and the initial model count zero. Keep this when a reward change touches step
  accounting.
- Model changes may break old checkpoints; no backward compatibility is needed.
- Keep conventional ML names (V, L, B, N, logits, bs, ...); don't rename them.
- Inference keeps sampling stochastically; greedy mode is not the sampling switch.
- Commit only when the user asks, on a branch, and without a "Co-Authored-By: Claude" trailer.

## Known issue to fix along the way

`analysis_common.primary_objective` for case `cra` returns `-points[:, 0]` and calls it the
CRA-Index, but column 0 is −Cohesion. If the solution files still have the column order
(−Cohesion, Coupling, Length), the CRA-Index is `-(points[:, 0] + points[:, 1])`. Fix it after
checking the order; it changes the `best_primary` columns of every analysis script for CRA.

## Done when

- **Default unchanged.** With the feature off, training reproduces the current behaviour, and
  rewards are identical to before.
- **Info carries the objectives.** Reset and step info carry them, and the handshake carries
  their names.
- **Smoke runs behave as expected.** A short run with each new setting on CRA_80 shows rewards
  moving in the expected direction (e.g. Cohesion only: the episode return increases when
  Cohesion increases).
- **Scales are logged.** The logged per-objective scales are of comparable size after warm-up.
- **The pipeline runs end to end.** The settings are recorded per run, and the experiment script
  and the evaluation run end to end on the smoke runs.
- **Your report lists:**
  - what the reward was before (the three questions above);
  - the hyperparameter syntax;
  - the Tchebycheff reference chosen;
  - how sprint planning constraints were handled;
  - the exact commands for the full feasibility runs;
  - anything in this file that did not match the code.

## Freezing the scales (decision of 2026-12-02)

The scales keep updating throughout training; `rew_norm_freeze_after=-1` is the default, also in
`experiments/mo_reward.sh`. The original plan froze them (at 10k steps) so that w keeps a fixed
meaning. Tested on CRA_80, 300k training FEs, seeds 42, 17, 92
(`evaluation/results/mo-reward/s300k-cra-CRA_80/nofreeze/`, `.../freeze_study.md`):

- **The weights keep their leverage.** Without a freeze, 0.9/0.1, 0.5/0.5 and 0.1/0.9 end in distinct
  regions (Coupling gain per episode 26, 106, 144; Cohesion gain 26, 23, 6). The updating scales
  compress the leverage: the effective exchange rates σ_Coupling/σ_Cohesion × w_Coh/w_Coup end at
  15.4, 4.9 and 2.2 (7× apart for nominal weight ratios 81× apart).
- **Self-balancing.** An objective whose gains grow gets a larger σ and so less weight; for 0.5/0.5 the
  exchange rate peaks near 33 Coupling per Cohesion unit and falls to about 5, which is what lets the
  policy find the Cohesion moves. A freeze at 10k fixes it near 10, at 50k/100k near 30 (Cohesion
  moves rarely found). At 300k the 0.5/0.5 rate was still falling; whether it settles over longer
  training is untested.
- **Sampling within 100k FEs (final policies).** No freeze 0.5/0.5: HV 0.777 (trade-off plane) /
  0.654 (all objectives) vs 0.751 / 0.569 with the 10k freeze, with lower spread over seeds; it is
  above every NSGA-II run on 3/3 seeds in both views.
- **No per-instance tuning.** The best freeze point depends on episode length and on how often the
  policy was updated before it; no freeze has no such knob. Major frameworks (SB3, Baselines) update
  the running statistics during training as well.

Caveat for checkpoint selection: the best-policy metric is the scaled training return, whose scale
drifts without a freeze. Comparisons across checkpoints are therefore biased (e.g. the best saved
no-freeze checkpoints were at 128k–261k FEs and sampled HV 0.59, the final ones 0.78). Use the final
policy (`--keep-checkpoints all`, last `ac_*`) or a raw-objective metric for selection.
