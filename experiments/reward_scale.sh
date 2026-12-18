#!/bin/bash
# Reward scale on mixed sizes: does one scale per objective for all models (reward_scale=pooled) cost
# quality against one scale per model (reward_scale=model), especially on the small benchmarks?
# If it does, scales per size bin are worth building for large datasets; if not, pooled is enough.
# Usage: experiments/reward_scale.sh [cra|sp|slb]...   (default: cra)
#   RUNS=5 seeds per setting (default 5); a rerun skips finished seeds, so RUNS=10 later adds five.
#   SMOKE=1 trains 1 seed for 10k FEs as rewscale-smoke-*, to check a machine; delete those run folders
#   afterwards.
#
# Both settings train on the same 40 models, spread over the whole benchmark size range (train-40 of the
# v2 RQ1 dataset, generated here when missing), with the RQ2 settings: 1M FEs, no early stopping, the
# objectives weighted equally. Only reward_scale differs. Seeds alternate between the settings, so an
# interrupted experiment still holds comparable pairs.
# The final policy then samples one batch of 100 episodes on each benchmark instance of the case.
# Compare the HV per benchmark, not the training returns: these are in units of each setting's own scales.
#
# Needs .env, the conda environment and a built server. Port 8000 must be free.
# Results: GNN-MT/models/rl/<case>/rewscale-<case>-n40-<pooled|model>/<seed>-<ts>/ with
# final_eval/test/<benchmark>/nn-solutions.txt, train_log.jsonl, final_model.pth and runtimes.json.
# Analysis: see "Reward scale on mixed sizes" in experiments/README.md.
cd "$(dirname "$0")/.." || exit 1
set -e
CASES=("$@")
(( ${#CASES[@]} )) || CASES=(cra)

RUNS=${RUNS:-5}
FES=1000000
EVAL_K=100
NAME=rewscale
if [[ -n $SMOKE ]]; then RUNS=1; FES=10000; EVAL_K=20; NAME=rewscale-smoke; fi

HP="hidden_dim=128 graph_encoder=gatv2 encoder_heads=8 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn es_patience=0"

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
    for scale in pooled model; do
      ./train_agent.sh --case "$c" --run "$run" --fes "$FES" --n-envs 20 --env-assignment cycle --partial_trajectories \
        --train-path "$D/train-40" --test-path "models/benchmark/$c" --eval-k "$EVAL_K" --final-policy final \
        --experiment-name "$NAME-$c-n40-$scale" --hyperparams "$HP $REWARD reward_scale=$scale"
    done
  done
done
