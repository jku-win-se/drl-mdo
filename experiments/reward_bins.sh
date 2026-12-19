#!/bin/bash
# Number of size bins for the reward scales (reward_scale=bins) on 1,000 training models of mixed sizes.
# Usage: experiments/reward_bins.sh [cra|sp|slb]...   (default: cra)
#   BINS="5 10 20" bin counts; RUNS=3 seeds per count. A rerun skips finished seeds.
#   SMOKE=1 trains 1 seed for 10k FEs as rewbins-smoke-*, to check a machine; delete those run folders
#   afterwards.
#
# All settings train on train-1000 of the v2 RQ1 dataset (generated here when missing), which covers the
# benchmark size range, with the RQ2 settings: 1M FEs, no early stopping, the objectives weighted equally.
# Only the number of bins differs. Bins span equal ratios of the input model's size. Seeds alternate
# between the settings, so an interrupted experiment still holds comparable runs.
# The final policy then samples one batch of 100 episodes on each benchmark instance of the case.
#
# Needs .env, the conda environment and a built server. Port 8000 must be free.
# Results: GNN-MT/models/rl/<case>/rewbins-<case>-n1000-b<bins>/<seed>-<ts>/ with
# final_eval/test/<benchmark>/nn-solutions.txt, reward_scales.json, train_log.jsonl and runtimes.json.
# Analysis: see "Number of size bins" in experiments/README.md.
cd "$(dirname "$0")/.." || exit 1
set -e
CASES=("$@")
(( ${#CASES[@]} )) || CASES=(cra)

BINS=${BINS:-5 10 20}
RUNS=${RUNS:-3}
FES=1000000
EVAL_K=100
NAME=rewbins
if [[ -n $SMOKE ]]; then RUNS=1; FES=10000; EVAL_K=20; NAME=rewbins-smoke; fi

HP="hidden_dim=128 graph_encoder=gatv2 encoder_heads=8 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn es_patience=0 reward_scale=bins"

for c in "${CASES[@]}"; do
  case $c in
    cra) REWARD="reward_objectives=Cohesion,Coupling reward_weights=0.5,0.5" ;;
    sp) REWARD="reward_objectives=CustomerImportanceDev,SprintEffortDev reward_weights=0.5,0.5 reward_constraint_weight=0" ;;
    slb) REWARD="reward_objectives=StandardDeviation" ;;
    *) echo "unknown case '$c'" >&2; exit 1 ;;
  esac
  # The same dataset as experiments/datasets.sh rq1; skipped if it exists.
  D="models/generated/$c/rq1/v2-seed-1"
  ./generate_dataset.sh --case "$c" --train 20,40,80,1000 --test 20 --seed 1 --out "$D"

  for run in $(seq 1 "$RUNS"); do
    for bins in $BINS; do
      ./train_agent.sh --case "$c" --run "$run" --fes "$FES" --n-envs 20 --env-assignment cycle --partial_trajectories \
        --train-path "$D/train-1000" --test-path "models/benchmark/$c" --eval-k "$EVAL_K" --final-policy final \
        --experiment-name "$NAME-$c-n1000-b$bins" --hyperparams "$HP $REWARD reward_size_bins=$bins"
    done
  done
done
