#!/bin/bash
# pre_rq1a: hidden_dim (64, 32) x mini_batch_size (128, 256, 512) at 20 envs x 100 steps
# (2000 FEs per iteration).
# Sage encoder, training-set size 20.
# Usage: experiments/pre_rq1a.sh <cra|slb|sp>
# Needs the RQ1 dataset, generated once beforehand (see README.md).
c=${1:?usage: $0 <cra|slb|sp>}
cd "$(dirname "$0")/.." || exit 1

# Shared by every run below: 3 seeds, each until 3 validation phases in a row (120k FEs) bring no
# better validation reward (cap 1M FEs). Validation every 20 iterations (40k FEs) with 20 episodes
# per model, its solutions saved; the best policy by validation reward then runs on the test set,
# sampled (20 episodes per model) and greedy.
D="models/generated/$c/rq1/12"
ARGS=(--case "$c" --runs 3 --fes 1000000 --n-envs 20 --env-assignment cycle --eval-k 20 --partial_trajectories
  --val-path "$D/val" --test-path "$D/test" --eval-interval 20 --eval-save-solutions
  --select-on val --final-mode both)
HP="n_steps=100 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
graph_encoder=sage node_decoder=rnn \
es_patience=3 es_min_timesteps=0"

n=20
enc=sage
for hidden in 64 32; do
  for mb in 128 256 512; do
    ./train_agent.sh "${ARGS[@]}" --train-path "$D/train-$n" \
      --experiment-name "pre_rq1a-${enc}-n${n}-h${hidden}-mb${mb}" \
      --hyperparams "$HP graph_encoder=$enc hidden_dim=$hidden mini_batch_size=$mb"
  done
done
