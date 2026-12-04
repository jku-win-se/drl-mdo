#!/bin/bash
# RQ2 pilot: how long must a matched policy train, 500k or 1M FEs? One seed per case on its largest
# benchmark instance (CRA_160, SP with 124 items, SLB with 100 stacks), which sees the fewest episodes
# per FE and so learns slowest per FE. Each trains for 1M FEs on its matched dataset, with a checkpoint
# every 100k FEs.
# Usage: experiments/rq2_pilot.sh [cra|sp|slb]...   (default: cra sp slb, one after another)
#   SMOKE=1 trains 10k FEs (checkpoint every 5k) as rq2pilot-smoke-<case>-<instance> on the same dataset,
#   to check a new machine in minutes; delete those run folders afterwards.
#
# Decision, made on the training curves, not on the benchmark: the raw episode improvement of each
# objective (episode_improvement_raw/<objective> in train_log.jsonl). Matched models share their
# scales, so these are comparable across the models and need no validation set. Flat by 500k FEs:
# every RQ2 run trains 500k FEs; otherwise 1M. The learning rate does not depend on the budget, so
# ac_fe500000.pth is what a 500k run of the same seed delivers, and the pilot seed counts either way.
#   python evaluation/scripts/train_reward_over_fes.py --runs GNN-MT/models/rl/cra/rq2pilot-cra-CRA_160 \
#     --metric episode_improvement_raw/Cohesion --smooth 10 --out evaluation/results/rq2-pilot/cra
#   (likewise Coupling; SP CustomerImportanceDev, SprintEffortDev; SLB "Standard Deviation")
#
# Matched dataset, generated here when missing: 1,000 training models, size and every other property
# within 5% of the benchmark's, whole numbers rounded outward (generate_dataset.sh --match), in
# models/generated/<case>/rq2/<instance>/train-1000. The 20 envs cycle through them. Generation is
# deterministic, but to train on identical models on two machines, copy the folder rather than
# regenerating it.
# Training: the RQ1a pilot's settings (GATv2 for all cases, 8 heads of 16, hidden_dim=128). The reward setting
# weights the objectives equally (CRA Cohesion and Coupling; SP the two deviations, without a
# constraint term: the server masks moves until all items are assigned, so plans end feasible;
# SLB StandardDeviation alone), with one reward scale per objective for all models (reward_scale=pooled). No validation set, no early stopping (es_patience=0), no test set.
#
# Machine: needs .env, the conda environment, and a server built with server-executables/build.sh
# from a MOMoT2 checkout ($MOMOT_ROOT) whose ModelGenerator.java has --match (the in-repo copy is
# momot-rl-env-api/examples/org.learnapi/src/learnapi/ModelGenerator.java). Port 8000 must be free.
# Results: GNN-MT/models/rl/<case>/rq2pilot-<case>-<instance>/<seed>-<ts>/ with train_log.jsonl,
# ac_fe<N>.pth, final_model.pth and runtimes.json; logs in server-executables/logs/.
cd "$(dirname "$0")/.." || exit 1
set -e
CASES=("$@")
(( ${#CASES[@]} )) || CASES=(cra sp slb)

FES=1000000
CHECKPOINT_FES=100000
NAME=rq2pilot
if [[ -n $SMOKE ]]; then FES=10000; CHECKPOINT_FES=5000; NAME=rq2pilot-smoke; fi
TRAIN=1000
DATA_SEED=1

HP="hidden_dim=128 graph_encoder=gatv2 encoder_heads=8 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn reward_scale=pooled es_patience=0"

for c in "${CASES[@]}"; do
  case $c in
    cra) instance=CRA_160; REWARD="reward_objectives=Cohesion,Coupling reward_weights=0.5,0.5" ;;
    sp) instance=sprint-planning-model-6-stakeholders-124-items
      REWARD="reward_objectives=CustomerImportanceDev,SprintEffortDev reward_weights=0.5,0.5 reward_constraint_weight=0" ;;
    slb) instance=model_hundred_stacks; REWARD="reward_objectives=StandardDeviation" ;;
    *) echo "unknown case '$c'" >&2; exit 1 ;;
  esac
  D="models/generated/$c/rq2/$instance"
  ./generate_dataset.sh --case "$c" --match "models/benchmark/$c/$instance.xmi" --train "$TRAIN" \
    --seed "$DATA_SEED" --out "$D" || {
    echo "Generating $D failed; does the server build's ModelGenerator have --match (see the header)?" >&2
    exit 1
  }
  ./train_agent.sh --case "$c" --run 1 --fes "$FES" --n-envs 20 --env-assignment cycle --partial_trajectories \
    --train-path "$D/train-$TRAIN" --checkpoint-fes "$CHECKPOINT_FES" \
    --experiment-name "$NAME-$c-$instance" --hyperparams "$HP $REWARD"
done
