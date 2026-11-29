#!/bin/bash
# RQ2: search on single instances. Every env starts from and resets to the same benchmark instance;
# training runs for that instance's FE budget, the FEs NSGA-II needs to converge there.
# Usage: experiments/rq2.sh <cra|slb|sp> [RUNS]
#   RUNS  seeds per instance (default 5): the first RUNS of the seeds in train_agent.sh. Seeds that
#         already completed are skipped, so a later run with 10 only adds seeds 6-10.
# Example: for c in slb cra sp; do experiments/rq2.sh $c 5; done
#
# The result is the training archive: after every rollout the server writes the non-dominated set of
# all states visited so far, with the FE count, to
# server-executables/output/nn_logs/<case>/rq2-<case>-<instance>/<seed>-<ts>/running-solutions.txt.
# Training stops after the first rollout that reaches the budget, so cut the archive at the budget.
# No early stopping (es_patience=0), no validation and no final evaluation, which would cost FEs
# beyond the budget.
c=${1:?usage: $0 <cra|slb|sp> [RUNS]}
RUNS=${2:-5}
cd "$(dirname "$0")/.." || exit 1
set -e

case $c in
  cra) ENC=gatv2 ;;
  slb) ENC=sage ;;
  sp) ENC=gatv2 ;;
  *) echo "unknown case '$c'" >&2; exit 1 ;;
esac

# Chosen in rq2_tuning.sh.
EPOCHS="n_updates_per_iteration=4 target_kl=0"
NORM="normalize_rewards=True"

HP="hidden_dim=64 n_steps=100 mini_batch_size=256 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian time_feature=False \
node_decoder=rnn graph_encoder=$ENC $EPOCHS $NORM \
es_patience=0"

for m in models/benchmark/"$c"/*.xmi; do
  instance=$(basename "$m" .xmi)
  # FE budget per instance: the FEs NSGA-II needs to converge on it.
  case $instance in
    model_ten_stacks) FES= ;;
    model_twentyfive_stacks) FES= ;;
    model_fifty_stacks) FES= ;;
    model_hundred_stacks) FES= ;;
    CRA_18) FES= ;;
    CRA_35) FES= ;;
    CRA_80) FES= ;;
    CRA_160) FES= ;;
    sprint-planning-model-4-stakeholders-42-items) FES= ;;
    sprint-planning-model-5-stakeholders-64-items) FES= ;;
    sprint-planning-model-5-stakeholders-119-items) FES= ;;
    sprint-planning-model-6-stakeholders-124-items) FES= ;;
  esac
  if [[ -z "$FES" ]]; then
    echo "No FE budget for $instance; set it in $0" >&2
    exit 1
  fi
  ./train_agent.sh --case "$c" --runs "$RUNS" --fes "$FES" --n-envs 20 --partial_trajectories \
    --train-path "$m" --experiment-name "rq2-$c-$instance" --hyperparams "$HP"
done
