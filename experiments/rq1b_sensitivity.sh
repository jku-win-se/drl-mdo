#!/bin/bash
# RQ1b: one-at-a-time sensitivity of the encoder chosen in RQ1a (GATv2 for CRA and SP, SAGE for SLB)
# with the RNN decoder, around the RQ1a setting.
# Usage: experiments/rq1b_sensitivity.sh <cra|slb|sp> [RUNS] [FACTORS]
#   RUNS  seeds per configuration (default 3): the first RUNS of the seeds in train_agent.sh, the
#         same as in RQ1a. Seeds that already completed are skipped, so a later run with 10 only
#         adds the 7 missing ones.
#   FACTORS  comma-separated subset of lr,width,depth,entropy (default all of them).
# Example: for c in slb cra sp; do experiments/rq1b_sensitivity.sh $c 3; done
#          for c in slb cra sp; do experiments/rq1b_sensitivity.sh $c 10 entropy; done
#
# Each factor varies on its own, the rest stays at the RQ1a setting (lr=3e-4, 3 encoder layers,
# 1 decoder layer, hidden_dim=64). The RQ1a runs rq1a-<case>-n20-p5-<encoder>-rnn (same seeds) are
# the middle level of every factor: lr 3e-4, width 64, depth 3. The learning rate goes up only to
# 1e-3: in a pilot, 3e-3 diverged for one of two SLB seeds (rq1b-slb-sage-lr0.003). Depth is the
# number of encoder layers (the receptive field in hops); the decoder RNNs keep 1 layer. With
# GATv2's 4 attention heads, width 32 gives 8 dimensions per head.
# The entropy coefficient (default 0.01) is the shared one of the rule, node and value heads; their
# own coefficients stay unset and follow it.
c=${1:?usage: $0 <cra|slb|sp> [RUNS] [FACTORS]}
RUNS=${2:-3}
FACTORS=${3:-lr,width,depth,entropy}
want() { [[ ",$FACTORS," == *",$1,"* ]]; }
cd "$(dirname "$0")/.." || exit 1
set -e

case $c in
  cra) ENC=gatv2 ;;
  slb) ENC=sage ;;
  sp) ENC=gatv2 ;;
  *) echo "unknown case '$c'" >&2; exit 1 ;;
esac

# As in rq1a_encoder.sh: until 5 validation phases in a row (100k FEs) bring no better validation
# reward, but not before 100k FEs (cap 1M FEs); validation every 10 iterations with 20 episodes per
# model; the best policy by validation reward then runs on the test set, sampled and greedy.
D="models/generated/$c/rq1/12"
ARGS=(--case "$c" --runs "$RUNS" --fes 1000000 --n-envs 20 --env-assignment cycle --eval-k 20 --partial_trajectories
  --train-path "$D/train-20" --val-path "$D/val" --test-path "$D/test" --eval-interval 10 --eval-save-solutions
  --select-on val --final-mode both)
# Later keys override earlier ones, so each run below appends the values it changes.
HP="hidden_dim=64 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn graph_encoder=$ENC \
es_patience=5 es_min_timesteps=100000"

# Learning rate
if want lr; then
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-lr0.001" --hyperparams "$HP lr=1e-3"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-lr0.0001" --hyperparams "$HP lr=1e-4"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-lr0.00003" --hyperparams "$HP lr=3e-5"
fi

# Width: hidden_dim of the encoder and the decoders
if want width; then
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-w32" --hyperparams "$HP hidden_dim=32"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-w128" --hyperparams "$HP hidden_dim=128"
fi

# Depth: encoder layers; the decoder RNNs keep 1 layer
if want depth; then
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-d2" --hyperparams "$HP encoder_layers=2"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-d4" --hyperparams "$HP encoder_layers=4"
fi

# Entropy coefficient
if want entropy; then
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-ent0.1" --hyperparams "$HP entropy_coef=0.1"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-ent0.05" --hyperparams "$HP entropy_coef=0.05"
  ./train_agent.sh "${ARGS[@]}" --experiment-name "rq1b-$c-$ENC-ent0.001" --hyperparams "$HP entropy_coef=0.001"
fi
