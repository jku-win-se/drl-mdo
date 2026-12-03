#!/bin/bash
# Multi-objective reward settings (feasibility): train one policy per reward setting on one benchmark
# instance, so the archives can be compared with NSGA-II and merged. See multi-objective-reward.md.
# Usage: experiments/mo_reward.sh <cra|sp> [sum|tcheby] [RUNS] [FES]
#   sum     (default) the server-reward run, each objective alone, and the weighted sums 0.9/0.1,
#           0.5/0.5, 0.1/0.9: 6 runs per seed
#   tcheby  the three weightings with Tchebycheff (the other runs would be identical to sum's)
#   RUNS    seeds (default 1), the first RUNS of train_agent.sh; seeds are the outer loop, so an
#           interrupted batch leaves complete sets of settings for the finished seeds
#   FES     budget per setting (default 100000, the NSGA-II budget of the instance). Every setting
#           gets the full budget, which answers whether DRL reaches the EA's region at all; the
#           merged set of all settings then costs 6x (sum) the FEs of one NSGA-II run.
# Environment: FREEZE (default -1: never) steps per model after which the reward scales freeze, for
#   every setting including the server-reward run. The scales keep tracking the policy by default
#   (as SB3's VecNormalize does during training); on CRA_80 this sampled as well as or better than a
#   freeze at 10k and needs no per-instance freeze point. PREFIX (default mo) of the experiment names;
#   N_ENVS (default 20) and N_STEPS (default 100): steps per PPO iteration are N_ENVS x N_STEPS.
#   EPOCHS (default 4) PPO epochs per iteration (n_updates_per_iteration); other values append -e<EPOCHS>.
#   ONLY (default: all) a regex on the setting suffix, e.g. ONLY='^sum-Cohesion0.5-Coupling0.5$'.
#
# Experiments: <PREFIX>-<case>-<instance>-server, <PREFIX>-<case>-<instance>-sum-<Objective>1,
#   <PREFIX>-<case>-<instance>-<sum|tcheby>-<A><wA>-<B><wB>, each with -freeze<FREEZE> appended when
#   FREEZE >= 0 and -e<EPOCHS> when EPOCHS != 4. Runs from before 2026-12-02 (smoke, b1/b2, long1m, s300k) froze at 10000 without
#   that suffix; their no-freeze variants carry -nofreeze. Archives (all feasible states visited,
#   with the FE count after every rollout) are in
#   server-executables/output/nn_logs/<case>/<experiment>/<seed>-<ts>/running-solutions.txt;
#   evaluate with evaluation/scripts/mo_reward_eval.py.
c=${1:?usage: $0 <cra|sp> [sum|tcheby] [RUNS] [FES]}
SCAL=${2:-sum}
RUNS=${3:-1}
FES=${4:-100000}
FREEZE=${FREEZE:--1}
PREFIX=${PREFIX:-mo}
N_ENVS=${N_ENVS:-20}
N_STEPS=${N_STEPS:-100}
EPOCHS=${EPOCHS:-4}
ONLY=${ONLY:-}
cd "$(dirname "$0")/.." || exit 1
set -e

case $c in
  cra) ENC=gatv2; instance=CRA_80; A=Cohesion; B=Coupling ;;
  sp) ENC=gatv2; instance=sprint-planning-model-5-stakeholders-119-items; A=CustomerImportanceDev; B=SprintEffortDev ;;
  *) echo "unknown case '$c'" >&2; exit 1 ;;
esac
case $SCAL in
  sum|tcheby) ;;
  *) echo "unknown scalarization '$SCAL'" >&2; exit 1 ;;
esac

# The e4-norm setting of rq2_tuning.sh / rq2.sh.
HP="hidden_dim=64 n_steps=$N_STEPS mini_batch_size=256 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian time_feature=False \
node_decoder=rnn graph_encoder=$ENC n_updates_per_iteration=$EPOCHS target_kl=0 normalize_rewards=True \
es_patience=0 rew_norm_freeze_after=$FREEZE"
ARGS=(--case "$c" --fes "$FES" --n-envs "$N_ENVS" --partial_trajectories
  --train-path "models/benchmark/$c/$instance.xmi")
name="$PREFIX-$c-$instance"
suffix_freeze=""
if (( FREEZE >= 0 )); then suffix_freeze="-freeze$FREEZE"; fi
if (( EPOCHS != 4 )); then suffix_freeze+="-e$EPOCHS"; fi

# Settings as "experiment suffix|reward hyperparameters".
SETTINGS=()
if [[ $SCAL == sum ]]; then
  SETTINGS+=("server|" "sum-${A}1|reward_objectives=$A" "sum-${B}1|reward_objectives=$B")
fi
for w in "0.9 0.1" "0.5 0.5" "0.1 0.9"; do
  read -r wa wb <<< "$w"
  SETTINGS+=("$SCAL-$A$wa-$B$wb|reward_objectives=$A,$B reward_weights=$wa,$wb reward_scalarization=$SCAL")
done

for ((run = 1; run <= RUNS; run++)); do
  for setting in "${SETTINGS[@]}"; do
    suffix=${setting%%|*}
    reward=${setting#*|}
    if [[ -n $ONLY && ! $suffix =~ $ONLY ]]; then continue; fi
    ./train_agent.sh "${ARGS[@]}" --run "$run" --experiment-name "$name-$suffix$suffix_freeze" --hyperparams "$HP $reward"
  done
done
