# Running the experiments

Run each subexperiment by hand, one case at a time. Evaluate its results, decide, edit the `SEL` block at the top of the later scripts, then start the next one. Each script takes only the case and calls `train_agent.sh` directly, with every setting written out. Seeds run strictly one after another, so each has the machine to itself and its runtime stays clean. A rerun skips finished seeds, so use a new experiment name if a setting changes.

Setup, once: set `CONDA_ENV`, `JAVA_BIN` and `ECLIPSE_PLUGINS` in `.env` (see `.env.example`), then run `server-executables/build.sh`. `server-executables/build/` is self-contained: on a machine without Eclipse, copy it over and skip the build.

Setup, once: generate the datasets of the current plan (generator v2; see the header of `datasets.sh`):

```sh
experiments/datasets.sh        # rq1: models/generated/<case>/rq1/v2-seed-1 (train-20/40/80/1000, test 20, no validation set)
                               # rq2: models/generated/<case>/rq2/<instance>/train-1000 for every benchmark
```

The RQ1 sizes and properties are drawn from 0.95 × the smallest to 1.05 × the largest benchmark value (`ranges.json` in each dataset); the RQ2 models lie within 5% of one benchmark's size and properties. No generated model equals a benchmark or another generated model, so the splits are disjoint. A folder that already holds a dataset is skipped. The older RQ1 scripts below (rq1a_encoder.sh to rq1f) still point at the datasets of the earlier generator (`rq1/12`, `rq1/seed-1`). RQ3 generates its datasets itself, one per seed, just before training it.

**How runs work**

- **RQ1a** trains until 10 validation phases in a row (one every 10 iterations, 50 episodes per validation model) bring no gain of 1% in the mean validation return, capped at 1M FEs (`--select-on val`).
- **RQ1b–e and RQ3** train to convergence: no gain of 1% in the training return across 15 passes over the training set, after at least 100k FEs. Both stop at 500k FEs at the latest; lower RQ3's cap in `rq3_ranges.sh` if RQ1 shows convergence well below it.
- **RQ2** trains matched policies for exactly 1M FEs per instance.
- **Fitness evaluations:** one FE is one step that returned a successor model.
- **Best policy:** the metric behind stopping (training return, or validation return in RQ1a) picks `best_model.pth`. After training, it samples one batch of 100 solutions (50 in RQ1a) on each model of the test dataset; RQ1a adds one greedy episode per model (`--final-mode both`).
- **Periodic validation** (`--val-path`) records solutions and returns per validation model. It picks the best policy only with `--select-on val`, as in RQ1a.

For the commands below (`c` is `cra`, `slb` or `sp`):

```sh
c=cra; R=GNN-MT/models/rl/$c; A=evaluation/scripts
```

Each run folder `$R/<experiment>/<seed>-<ts>/` holds:

| File | Holds |
| --- | --- |
| `best_model.pth` | Policy with the best training return |
| `final_model.pth` | Policy after the last update |
| `reward_scales.json` | With `reward_objectives`: the reward scale statistics at the end of training (pooled, and per model or size bin) and the size bin edges |
| `ac_fe<N>.pth` | With `--checkpoint-fes`: the policy once training reached N FEs |
| `ac_<iter>-<fe>-<metric>.pth` | Checkpoints at improvements, or at every tick with `--keep-checkpoints all` |
| `checkpoints.csv` | Per tick (one pass over the training set): iteration, FE, stored file, training metric, mean and std of raw return in the window, `is_best`. These describe the moving policy on training models |
| `final_eval/test/<model>/nn-solutions.txt` | FE line, then the archive of the batch of 100 |
| `train_log.jsonl` | Per iteration: training metrics, invalid-action share |
| `run_args.json` | Arguments, dataset paths, commit, hardware |
| `runtimes.json` | Training and mask seconds, FEs to convergence; per model, the batch's seconds and FEs. Written last, so it marks the seed complete |

## RQ1a pilot: training budget of range policies (5 seeds per case, 1M FE)

First stage of the RQ1a rerun on the v2 dataset: GATv2 for all cases with 8 attention heads of 16 dimensions (hidden_dim=128), 5 seeds, 1M FEs, no early stopping, a checkpoint every 100k FEs, no validation set. The test set runs the final policy after the last update.

```sh
experiments/datasets.sh rq1
SMOKE=1 experiments/rq1a_pilot.sh cra   # optional: 1 seed, 10k FEs, to check a new machine
experiments/rq1a_pilot.sh               # cra, sp, slb, one after another
```

**Produces:** `$R/rq1a-pilot-$c-n20-gatv2-h8x16/<seed>-<ts>/` with `train_log.jsonl`, `ac_fe100000.pth` … `ac_fe1000000.pth`, `final_model.pth`, `final_eval/test/` and `runtimes.json`.

**Decide:** the fixed FE budget for the later runs, from the training curves and, if needed, the checkpoints sampled on the test set (see the header of `rq1a_pilot.sh`).

## Pilot checkpoints: test HV (RQ1a) and HV against NSGA-II (RQ2) per 100k FEs

Samples every checkpoint of both pilots: RQ1a's on the test set (one batch of 20 episodes per test model), RQ2's on its benchmark instance until the EA budget B, with 3 sampling seeds. Resumes where it stopped.

```sh
SMOKE=1 CASES=cra experiments/pilot_checkpoints.sh   # optional: one checkpoint, a few minutes
experiments/pilot_checkpoints.sh                     # rq1a, then rq2; or name one part
python evaluation/scripts/pilot_checkpoints.py       # needs the NSGA-II runs for rq2, see below
```

**Produces:** `<run>/sampling_curve/ckpt-eval/test-fe<k>/` and `.../bench-fe<k>-s<seed>/`. For the RQ2 comparison, copy the NSGA-II runs of the three instances to `evaluation/results/ea/<instance>/<group>/<config>/run_<n>.csv` (`--ea-include` picks the config if several match).

**Gives:** `evaluation/results/pilots/`:
- `rq1a_checkpoints.{md,csv,pdf}`: test HV over training FEs, IQM with a 95% stratified bootstrap CI, and the suggested budget, i.e. the first checkpoint within the CI of the last one.
- `rq2_checkpoints.{md,csv}`, `rq2_<case>.pdf`: HV at B per checkpoint against NSGA-II, plus S* and break-even per checkpoint.
- `rq2_<case>_tradeoff.pdf`: per checkpoint, the front in the trade-off plane against NSGA-II's.

## RQ1a: encoder

```sh
experiments/rq1a_encoder.sh $c
```

**Produces:** `$R/rq1a-{sage,gatv2}-n{20,40,60}/<seed>-<ts>/`, trained on `models/generated/$c/rq1/seed-1/train-<n>/`, validated on its `val/` and tested on its `test/`. Besides the files above:
- `eval_solutions/stochastic/<model>/iter<N>-t<FE>/nn-solutions.txt`: solutions of each validation phase per validation model.
- `val_returns.csv`: mean and std return per validation phase and model.
- `checkpoints.csv`: one row per validation phase, with the mean validation return as the metric.
- `final_eval/test-greedy/<model>/nn-solutions.txt`: the single greedy episode of the best policy.

**Analyze:**

```sh
O=evaluation/rq1-learnability/encoder/$c
python $A/hv_over_fes.py     --runs $R/rq1a-* --source validation --out $O/val
python $A/reward_over_fes.py --runs $R/rq1a-* --out $O
python $A/rank_configs.py    --runs $R/rq1a-* --out $O
python $A/compare_hv.py      --runs $R/rq1a-* --out $O
python $A/compare_hv.py      --runs $R/rq1a-* --dataset test-greedy --out $O
python $A/runtimes.py        --runs $R/rq1a-* --out $O
```

**Gives:** validation HV over FEs (`$O/val/`), `reward_over_fes.pdf` (here the validation return per phase), `ranks.csv`, `ranks.tex`, `hv_test.csv`, `hv_test.tex` (sampled) and `hv_test-greedy.csv`, `hv_test-greedy.tex` (greedy), `runtimes.csv`.

**You decide:** the encoder per domain. Set it in the `SEL` block of the later scripts, e.g. `cra) SEL="graph_encoder=gatv2" ;;`.

## RQ1b: hyperparameter sensitivity (GATv2 for CRA and SP, SAGE for SLB; RNN decoder)

```sh
for c in slb cra sp; do experiments/rq1b_sensitivity.sh $c 3; done    # 3 seeds per configuration
for c in slb cra sp; do experiments/rq1b_sensitivity.sh $c 10; done   # later: adds seeds 4-10
```

One factor at a time around the RQ1a setting: lr 1e-3 / 1e-4 / 3e-5, width (`hidden_dim`) 32 / 128,
depth (`encoder_layers`; the decoder RNNs keep 1 layer) 2 / 4, entropy coefficient 0.1 / 0.05 / 0.001. The RQ1a runs
`rq1a-<case>-n20-p5-<encoder>-rnn` are the middle level of every factor (lr 3e-4, width 64, depth 3, entropy 0.01).

**Produces:** `$R/rq1b-<case>-<encoder>-{lr0.001,lr0.0001,lr0.00003,w32,w128,d2,d4,ent0.1,ent0.05,ent0.001}/<seed>-<ts>/`, files as in RQ1a.

**Analyze** one factor per call with the scripts in `evaluation/scripts`, e.g. the learning rate for CRA or SP
(SLB: `sage` in place of `gatv2`):

```sh
R=(../../GNN-MT/models/rl/$c/rq1b-$c-gatv2-lr0.0001 ../../GNN-MT/models/rl/$c/rq1a-$c-n20-p5-gatv2-rnn \
   ../../GNN-MT/models/rl/$c/rq1b-$c-gatv2-lr0.00003)
python results_table.py --runs "${R[@]}" --out ../results/rq1b/$c/lr
```

## RQ1c: masking on vs. off

```sh
experiments/rq1c_masking.sh $c
```

**Produces:** `$R/rq1c-masking-on/` and `$R/rq1c-masking-off/`, with invalid-action share in `train_log.jsonl` and mask time in `runtimes.json`. The masking-on runs are the selected setting and the reference for the next subexperiments.

**Analyze:**

```sh
O=evaluation/rq1-learnability/masking/$c
python $A/compare_hv.py --runs $R/rq1c-masking-* --reference rq1c-masking-on --out $O
python $A/runtimes.py   --runs $R/rq1c-masking-* --out $O
```

**Gives:** `$O/hv_test.csv`, `hv_test.tex`, `runtimes.csv`.

**You decide:** nothing carries forward, unless masking off wins.

## RQ1d: training-set size

```sh
experiments/rq1d_training_size.sh $c
```

**Produces:** `$R/rq1d-n20/<seed>-<ts>/`, trained on `train-20/`, which is contained in `train-40/`.

**Analyze:**

```sh
O=evaluation/rq1-learnability/training-size/$c
python $A/compare_hv.py      --runs $R/rq1c-masking-on $R/rq1d-n20 --reference rq1c-masking-on --out $O
python $A/reward_over_fes.py --runs $R/rq1c-masking-on $R/rq1d-n20 --out $O
python $A/runtimes.py        --runs $R/rq1c-masking-on $R/rq1d-n20 --out $O
```

**Gives:** `$O/hv_test.csv`, `hv_test.tex`, `reward_over_fes.pdf`, `runtimes.csv`.

**You decide:** RQ3's training size (`--train 40`, `train-40`, `es_tick_episodes=40`) and FE cap (`--fes`, just above the FEs to convergence that RQ1 shows), in `rq3_ranges.sh`.

## RQ1e: discounting

```sh
experiments/rq1e_gamma.sh $c
```

**Produces:** `$R/rq1e-gamma1/<seed>-<ts>/`.

**Analyze:**

```sh
O=evaluation/rq1-learnability/gamma/$c
python $A/compare_hv.py --runs $R/rq1c-masking-on $R/rq1e-gamma1 --reference rq1c-masking-on --out $O
python $A/runtimes.py   --runs $R/rq1c-masking-on $R/rq1e-gamma1 --out $O
```

**Gives:** `$O/hv_test.csv`, `hv_test.tex`, `runtimes.csv`.

**You decide:** whether to add `gamma=1.0` to `SEL`.

## RQ1f: continued sampling

Trains nothing: the stored policies of `rq1c-masking-on` sample 10 batches of 100 solutions on each held-out model.

```sh
experiments/rq1f_sampling.sh $c
```

**Produces:** `$R/rq1c-masking-on/<seed>-<ts>/sampling_curve/heldout/<model>/nn-solutions.txt`, with an FE line and the archive per batch, and `runtimes.json` with the seconds per batch.

**Analyze:**

```sh
O=evaluation/rq1-learnability/sampling/$c
python $A/hv_over_fes.py --runs $R/rq1c-masking-on --source sampling --dataset heldout --out $O
```

**Gives:** `$O/hv_over_fes_sampling.pdf`, `.csv`.

**You decide:** whether RQ3 should sample more than one batch. To change it, raise `--eval-k` in `rq3_ranges.sh`, or sample stored RQ3 policies with `run_policy.sh --mode batches`.

## RQ2: matched policies (10 seeds per instance, 1M FE)

One matched policy per benchmark instance, trained on its matched dataset (`models/generated/$c/rq2/<instance>/train-1000`) with the RQ2 pilot's settings for 1M FEs, with a checkpoint every 100k FEs, 10 seeds each. The pilot's seed 42 is copied in as run 1 on CRA_160, SP 124 and SLB 100. Then every seed samples its benchmark instance with each of its checkpoints (1M first, then 100k … 900k for break-even over the training budget) until the instance's EA budget B, once. About 95 h of training on the pilot machine and about 4 h of sampling per checkpoint (2 min per seed); shorten `CHECKPOINTS` in `rq2_sampling.sh` to sample fewer.

```sh
experiments/datasets.sh rq2      # once
experiments/rq2.sh               # train: 12 instances x 10 seeds, one instance after another
experiments/rq2_sampling.sh      # sample every checkpoint on the benchmark instances
```

**Produces:** `$R/rq2matched-$c-<instance>/<seed>-<ts>/` with `ac_fe100000.pth` … `ac_fe1000000.pth`, `final_model.pth`, `train_log.jsonl` and `runtimes.json`; sampling in `<run>/sampling_curve/rq2/fe<FE>/<instance>/nn-solutions.txt` (per batch the cumulative FEs, then the archive so far). Both scripts skip finished seeds on a rerun.

Pending: the analysis script (HV at B against the baselines, S* and break-even).

## RQ2 pilot: training budget of matched policies (1 seed per case, 1M FE)

The new RQ2 trains one matched policy per benchmark instance, on 1,000 generated models that resemble it (`generate_dataset.sh --match`), and samples it on that instance. The pilot decides whether those runs train 500k or 1M FEs. It trains one seed on the largest benchmark of each case, for 1M FEs, with a checkpoint every 100k FEs:

```sh
SMOKE=1 experiments/rq2_pilot.sh cra   # optional: 10k FEs, to check a new machine
experiments/rq2_pilot.sh               # cra, sp, slb, one after another
```

**Produces:** `models/generated/$c/rq2/<instance>/train-1000/`, and `$R/rq2pilot-$c-<instance>/<seed>-<ts>/` with `ac_fe100000.pth` … `ac_fe1000000.pth`, `final_model.pth` and `train_log.jsonl`.

**Analyze** the raw episode improvement of each objective (CRA Cohesion and Coupling, SP CustomerImportanceDev and SprintEffortDev, SLB "Standard Deviation"):

```sh
python $A/train_reward_over_fes.py --runs $R/rq2pilot-$c-* --metric episode_improvement_raw/Cohesion --smooth 10 --out evaluation/results/rq2-pilot/$c
```

**Decide:** curves flat by 500k FEs, so all RQ2 runs train 500k FEs; otherwise 1M. See the header of `rq2_pilot.sh`.

## RQ4: action masking (10 seeds, 1M environment steps)

What do the masks contribute, and does a policy trained with them depend on them? On the smallest and largest instance of CRA and SLB, policies trained with and without masks each sample the instance with and without masks:

| | Sampled with masks | Sampled without masks |
| --- | --- | --- |
| **Trained with masks** (the RQ2 policies) | A | B |
| **Trained without masks** | C | D |

A–D is the overall effect of masking, A–B how much a policy trained with masks depends on them, B–D whether training without masks teaches the constraints, and A–C the effect on what was learned, with sampling held equal.

Only the unmasked policies are trained (4 instances x 10 seeds), with RQ2's settings and matched datasets. Budgets count environment steps: an action that cannot be applied costs a step but is no FE. Every cell samples until the instance's RQ2 budget B in steps. Needs RQ2's run folders with `final_model.pth`.

```sh
SMOKE=1 experiments/rq4.sh slb   # optional: 1 seed, 10k steps, to check a machine
experiments/rq4.sh               # cra, slb, one after another
```

**Produces:** `$R/rq4unmasked-$c-<instance>/<seed>-<ts>/`, and `sampling_curve/rq4-masking-{on,off}/` in these and the `rq2matched-$c-<instance>` run folders.

**Analyze** (HV on RQ2's scale, so `evaluation/results/rq2/<case>/<instance>/hv.json` must exist):

```sh
python $A/rq4_masking.py --out evaluation/results/rq4
python $A/train_reward_over_fes.py --runs $R/rq2matched-$c-<instance> $R/rq4unmasked-$c-<instance> --smooth 10 --out evaluation/results/rq4/$c   # x-axis: updates of 2,000 steps
```

**Gives:** `rq4_cells.csv/.tex` (HV and share of valid actions), `rq4_tests.csv/.tex` (tests and A12), `rq4_failures.csv/.tex` (why actions failed: the first violated constraint) and `rq4_per_run.csv`.

**SP is left out:** its masks also hide moves that could be applied, until every item is assigned. The policies need this to reach feasible plans, so there masking does more than avoid invalid actions.

**Follow-up, does doing nothing explain CRA_160?** Two parts, compared by `python $A/rq4_noop.py`:

- `experiments/rq4_steps.sh` samples the unmasked CRA policies again without masks and records at which step of an episode actions fail (`step_*` in `runtimes.json`). No training. A policy that fails on purpose should do so late, once few moves improve the model.
- `experiments/rq4_noop.sh` trains 3 seeds (`rq4_noop.sh 10`: all) with every mask, plus a rule `doNothing` that leaves the model unchanged, costs a step and earns 0 (`masking=noop`). Their HV, sampled with masks and without `doNothing`, near cell C means that the option to do nothing explains the difference to A.

## RQ3: generalization (30 seeds, a new dataset per seed)

| Dataset | CRA features | SLB stacks | SP items | Benchmarks in range |
| --- | --- | --- | --- | --- |
| D_B1 | 16–19 | 9–11 | 37–46 | B1 |
| D_{[B1,B2]} | 16–38 | 9–27 | 37–70 | B1, B2 |
| D_{[B1,B3]} | 16–88 | 9–55 | 37–130 | B1–B3 |
| D_{[B1,B4]} | 16–176 | 9–110 | 37–136 | all |

Benchmarks outside a range are the extrapolation cases.

```sh
experiments/rq3_ranges.sh $c
```

**Produces:** `models/generated/$c/rq3-<range>/seed-<i>/` (run `i` of 30, generated just before it trains) and `$R/rq3-<range>/<seed>-<ts>/`, with `final_eval/test/<benchmark>/`, plus `best_model.pth` for later reuse with `run_policy.sh --checkpoint`.

**Analyze:**

```sh
O=evaluation/rq3-generalization/$c
python $A/compare_hv.py      --runs $R/rq3-* --out $O                          # ranges per benchmark
python $A/compare_hv.py      --runs $R/rq3-* $R/rq2-* --dataset any --out $O/vs-rq2  # reuse vs. per-instance, by model name
python $A/reward_over_fes.py --runs $R/rq3-* --out $O
python $A/runtimes.py        --runs $R/rq3-* --out $O
```

**Gives:** `$O/hv_test.csv`, `hv_test.tex`, `vs-rq2/hv_any.csv`, `vs-rq2/hv_any.tex`, `reward_over_fes.pdf`, `runtimes.csv`.

Pending until baselines exist: comparison against them and break-even n\*.

## Multi-objective reward settings (feasibility)

Does rewarding each objective separately, with its own scale, let DRL trade Coupling for Cohesion (CRA) or
one deviation for the other (SP), where NSGA-II's HV comes from? Background and decisions:
[multi-objective-reward.md](../multi-objective-reward.md).

A **reward setting** replaces the server reward by per-objective improvements, each divided by the running
std of its discounted return (per model, updated throughout training unless `rew_norm_freeze_after` is
set to a step count per model), then
scalarized. It is set through `--hyperparams`:

```sh
reward_objectives=Cohesion,Coupling reward_weights=0.9,0.1   # weights are normalized to sum 1
reward_scalarization=sum                                      # or tcheby: increase of min_k G_k/w_k + rho * weighted sum
reward_tcheby_rho=0.05 reward_constraint_weight=0             # SP: weight of the constraint component, outside the weights (0: the masking keeps plans feasible)
```

Names are the server's objective names, compared without spaces and case (`StandardDeviation` for SLB);
SolutionLength is not allowed (the archive covers length). Without `reward_objectives` the server reward
is used as before. With a reward setting, the episode return in the logs is the scaled, scalarized reward
before clipping; `train_log.jsonl` (and W&B) also get `episode_server_return`,
`episode_improvement_raw/<objective>`, `reward_scale/<model>/<component>` (their ratio is the raw scale
gap), `reward_component_std/<component>` (comparable once balanced) and, with constraints,
`feasible_step_share` and `feasible_final_share`.

```sh
experiments/mo_reward.sh cra            # CRA_80: server reward, Cohesion, Coupling, sum 0.9/0.1, 0.5/0.5, 0.1/0.9
experiments/mo_reward.sh sp             # SP 5 stakeholders / 95 items, same grid
experiments/mo_reward.sh cra tcheby     # the three weightings with Tchebycheff
```

One seed and 100k FEs per setting by default (`[RUNS] [FES]` as third and fourth argument); every
setting keeps updating its scales (`FREEZE=-1`; `FREEZE=<steps>` freezes them and appends
`-freeze<steps>` to the experiment names). **Produces:**
`server-executables/output/nn_logs/<case>/mo-<case>-<instance>-<setting>/<seed>-<ts>/running-solutions.txt`,
the archive of all feasible states visited.

**Analyze:** copy the EA and Q-learning runs to `evaluation/results/ea/<instance>/<group>/<config>/run_<n>.csv`, then

```sh
python evaluation/scripts/mo_reward_eval.py --case cra   # --ea-include <regex> picks EA configs
```

**Gives:** `evaluation/results/mo-reward/mo-<case>-<instance>/hv.md` (HV per setting, per merged set with
and without the server-reward run, and per EA archive; views: all objectives, trade-off plane, CRA-Index),
`tradeoff_settings.pdf` and `tradeoff_all.pdf`. Every DRL setting is FE-matched with an EA run; a merged set
of several settings is not.

## Reward scale on mixed sizes (3 seeds per setting, 1M FE)

Reward scales differ by model size: in the RQ2 runs, the Coupling scale grows 17-fold from CRA_18 to CRA_160. Does sharing one scale per objective across all sizes (`reward_scale=pooled`) cost quality against one scale per model (`reward_scale=model`)? Both settings train on the same 40 models over the whole benchmark size range; only `reward_scale` differs. The final policy samples one batch of 100 episodes on each benchmark.

```sh
SMOKE=1 experiments/reward_scale.sh   # optional: 1 seed, 10k FEs, to check a new machine
experiments/reward_scale.sh           # cra; or name the cases: cra sp slb
```

**Produces:** `$R/rewscale-$c-n40-<pooled|model>/<seed>-<ts>/` with `final_eval/test/<benchmark>/`, `train_log.jsonl` and `runtimes.json`.

**Analyze:**

```sh
python $A/compare_hv.py --runs $R/rewscale-$c-n40-pooled $R/rewscale-$c-n40-model \
  --reference rewscale-$c-n40-pooled --out evaluation/results/reward-scale/$c
```

**Gives:** `hv_test.csv` with one row per setting and benchmark, tested against pooled, and `hv_test_per_run.csv`. With 3 seeds per setting the Mann-Whitney test cannot reach p < 0.05 (its smallest p is 0.1), so read the A12 and the per-run values; `RUNS=5` adds two seeds. The training returns of the two settings are not comparable: each is in units of its own scales.

**Decide:** if per-model scales are better on the small benchmarks, scales per size bin are worth building for large datasets. If there is no clear difference, pooled is enough.

## Number of size bins (3 seeds per setting, 1M FE)

With many training models, each gets only a few episodes, too few for a scale of its own. `reward_scale=bins` shares one scale per objective among models of similar size. How many bins should it use (`reward_size_bins`: 5, 10 or 20)? All settings train on the same 1,000 models over the benchmark size range; only the number of bins differs. Bins span equal ratios of the input model's size (its step budget, which the server sets in proportion to the features, stacks or work items).

```sh
SMOKE=1 experiments/reward_bins.sh   # optional: 1 seed, 10k FEs, to check a new machine
experiments/reward_bins.sh           # cra; or name the cases: cra sp slb
```

**Produces:** `$R/rewbins-$c-n1000-b<bins>/<seed>-<ts>/` with `final_eval/test/<benchmark>/`, `reward_scales.json`, `train_log.jsonl` (`reward_scale/bin<i>/<objective>`) and `runtimes.json`.

**Analyze:**

```sh
python $A/compare_hv.py --runs $R/rewbins-$c-n1000-b5 $R/rewbins-$c-n1000-b10 $R/rewbins-$c-n1000-b20 \
  --reference rewbins-$c-n1000-b5 --out evaluation/results/reward-bins/$c
```

**Gives:** `hv_test.csv` and `hv_test_per_run.csv`. Read the per-run values; 3 seeds per setting cannot reach p < 0.05. The `rewscale-$c-n40-*` runs used 40 training models, so they differ from these in more than the scale.

## Run counts

| Subexperiments | Runs | FEs per run |
| --- | --- | --- |
| RQ1a | 6 settings × 3 domains × 5 seeds = 90 | Until validation patience, up to 1M |
| RQ1b–e | 12 settings × 3 domains × 5 seeds = 180 | To convergence, 100k–500k |
| RQ1f | No training | 10 batches of 100 per held-out model |
| RQ2 | 4 × 3 × 30 = 360 | 100k |
| RQ3 | 4 × 3 × 30 = 360 | To convergence, up to 500k |
