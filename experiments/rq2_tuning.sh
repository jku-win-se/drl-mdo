#!/bin/bash
# RQ2 tuning: PPO epochs per iteration x reward normalization, on the smallest benchmark instance of
# the case, at its FE budget; the rest as in rq2.sh. Set the winner in the EPOCHS and NORM lines there.
# Usage: experiments/rq2_tuning.sh <cra|slb|sp> [RUNS]
#   RUNS  seeds per configuration (default 3); completed seeds are skipped, as in rq2.sh.
#
# Epochs 4 (the RQ1 setting, target_kl=0), 10 and 20; with 10 and 20, target_kl=0.02 ends an update's
# epochs early once the policy moved too far from the one that collected the rollout.
c=${1:?usage: $0 <cra|slb|sp> [RUNS]}
RUNS=${2:-3}
cd "$(dirname "$0")/.." || exit 1
set -e

# The smallest instance and its FE budget, as in rq2.sh.
case $c in
  cra) ENC=gatv2; instance=CRA_18; FES= ;;
  slb) ENC=sage; instance=model_ten_stacks; FES= ;;
  sp) ENC=gatv2; instance=sprint-planning-model-4-stakeholders-42-items; FES= ;;
  *) echo "unknown case '$c'" >&2; exit 1 ;;
esac
if [[ -z "$FES" ]]; then
  echo "No FE budget for $instance; set it in $0" >&2
  exit 1
fi

HP="hidden_dim=64 n_steps=100 mini_batch_size=256 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian time_feature=False \
node_decoder=rnn graph_encoder=$ENC \
es_patience=0"
ARGS=(--case "$c" --runs "$RUNS" --fes "$FES" --n-envs 20 --partial_trajectories
  --train-path "models/benchmark/$c/$instance.xmi")

for norm in True False; do
  if [[ $norm == True ]]; then n=norm; else n=nonorm; fi
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq2tune-$c-e4-$n" \
    --hyperparams "$HP n_updates_per_iteration=4 target_kl=0 normalize_rewards=$norm"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq2tune-$c-e10-kl-$n" \
    --hyperparams "$HP n_updates_per_iteration=10 target_kl=0.02 normalize_rewards=$norm"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq2tune-$c-e20-kl-$n" \
    --hyperparams "$HP n_updates_per_iteration=20 target_kl=0.02 normalize_rewards=$norm"
done
