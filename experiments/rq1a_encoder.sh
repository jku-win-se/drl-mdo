#!/bin/bash
# RQ1a: graph encoder (sage, gatv2, transformer) with the RNN node decoder, training-set size 20.
# Usage: experiments/rq1a_encoder.sh <cra|slb|sp>
# Needs the RQ1 dataset, generated once beforehand (see README.md).
#
# The attention decoder was dropped after the encoder x decoder pilot (experiment names
# rq1a-<case>-n20-<encoder>-<decoder>): it never beat the RNN decoder and some of its runs collapsed
# after an oversized first PPO update.
c=${1:?usage: $0 <cra|slb|sp>}
cd "$(dirname "$0")/.." || exit 1

# Shared by every run below: 10 seeds, each until 5 validation phases in a row (100k FEs) bring no
# better validation reward, but not before 100k FEs (cap 1M FEs). Validation every 10 iterations
# (20k FEs) with 20 episodes per model, its solutions saved; the best policy by validation reward
# then runs on the test set, sampled (20 episodes per model) and greedy. No KL early stopping of
# PPO updates (target_kl=0).
D="models/generated/$c/rq1/12"
ARGS=(--case "$c" --runs 10 --fes 1000000 --n-envs 20 --env-assignment cycle --eval-k 20 --partial_trajectories
  --val-path "$D/val" --test-path "$D/test" --eval-interval 10 --eval-save-solutions
  --select-on val --final-mode both)
HP="hidden_dim=64 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn \
es_patience=5 es_min_timesteps=100000"

# p5: patience 5. A new name, so train_agent.sh does not skip seeds the pilot completed.
for enc in sage gatv2 transformer; do
  ./train_agent.sh "${ARGS[@]}" --train-path "$D/train-20" --experiment-name "rq1a-$c-n20-p5-$enc-rnn" \
    --hyperparams "$HP graph_encoder=$enc"
done
