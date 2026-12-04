#!/bin/bash
# RQ1a pilot: how long must a range policy train? First stage of the RQ1a rerun on the v2 dataset.
# GATv2 for all cases, 8 attention heads of 16 dimensions (hidden_dim=128), 5 seeds each, 1M FEs
# with no early stopping, a checkpoint every 100k FEs, trained on train-20.
# Usage: experiments/rq1a_pilot.sh [cra|sp|slb]...   (default: cra sp slb, one after another)
#   SMOKE=1 trains 1 seed for 10k FEs (checkpoint every 5k) as rq1a-pilot-smoke-<case>, to check a
#   new machine in minutes; delete those run folders afterwards.
#
# No validation set. The test set (20 models) runs the final policy (final_model.pth) right after the
# last update, sampled. The FE budget for the later runs is read off the training curves
# (train_log.jsonl) and, if needed, by sampling the ac_fe<N>.pth checkpoints on the test set.
# Reward: the objectives weighted equally (CRA Cohesion and Coupling; SP the two deviations, without a
# constraint term: the server masks moves until all items are assigned, so plans end feasible;
# SLB StandardDeviation), each scaled per model (reward_scale=model).
#
# Needs the v2 RQ1 datasets (experiments/datasets.sh rq1), .env, the conda environment and a built
# server. Port 8000 must be free.
# Results: GNN-MT/models/rl/<case>/rq1a-pilot-<case>-n20-gatv2-h8x16/<seed>-<ts>/ with train_log.jsonl,
# ac_fe<N>.pth, final_model.pth, final_eval/test and runtimes.json.
cd "$(dirname "$0")/.." || exit 1
set -e
CASES=("$@")
(( ${#CASES[@]} )) || CASES=(cra sp slb)

RUNS=5
FES=1000000
CHECKPOINT_FES=100000
NAME=rq1a-pilot
if [[ -n $SMOKE ]]; then RUNS=1; FES=10000; CHECKPOINT_FES=5000; NAME=rq1a-pilot-smoke; fi

HP="hidden_dim=128 graph_encoder=gatv2 encoder_heads=8 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn reward_scale=model es_patience=0"

for c in "${CASES[@]}"; do
  case $c in
    cra) REWARD="reward_objectives=Cohesion,Coupling reward_weights=0.5,0.5" ;;
    sp) REWARD="reward_objectives=CustomerImportanceDev,SprintEffortDev reward_weights=0.5,0.5 reward_constraint_weight=0" ;;
    slb) REWARD="reward_objectives=StandardDeviation" ;;
    *) echo "unknown case '$c'" >&2; exit 1 ;;
  esac
  D="models/generated/$c/rq1/v2-seed-1"
  [[ -f "$D/manifest.csv" ]] || { echo "$D is missing: run experiments/datasets.sh rq1 first" >&2; exit 1; }
  ./train_agent.sh --case "$c" --runs "$RUNS" --fes "$FES" --n-envs 20 --env-assignment cycle --partial_trajectories \
    --train-path "$D/train-20" --test-path "$D/test" --eval-k 20 \
    --checkpoint-fes "$CHECKPOINT_FES" --final-policy final \
    --experiment-name "$NAME-$c-n20-gatv2-h8x16" --hyperparams "$HP $REWARD"
done
