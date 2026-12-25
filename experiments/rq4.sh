#!/bin/bash
# RQ4: what masking the choice of nodes contributes. On the smallest and largest benchmark instance of each
# case, policies trained with and without node masks each sample the instance with and without them:
#
#                          sampled with masks        sampled without masks
#   trained with masks     A (the RQ2 policies)      B
#   trained without masks  C                         D
#
# "Without masks" frees the nodes and, in SLB, the amount from the load. The mask on rules stays on in every
# cell, so SP keeps the rule conditions that lead it to feasible plans. CRA and SLB have no such conditions.
#
# Usage: experiments/rq4.sh [cra|sp|slb]...   (default: cra sp slb, one after another)
#   SMOKE=1 trains one unmasked seed per instance for 10k steps as rq4smoke-<case>-<instance> and samples
#   it for 2k steps (C and D only), to check a machine; delete those run folders afterwards.
#
# Trained with masks: the 10 seeds of experiments/rq2.sh (final_model.pth); nothing is retrained.
# Trained without masks: the same seeds, matched datasets and settings, with masking=False and 1M environment
# steps. An action that cannot be applied costs a step but is no FE, so a budget in FEs would give the
# unmasked policies more training. With masks, steps and FEs are nearly the same, so RQ2's 1M FEs match.
# A checkpoint every 100k steps (ac_step<N>.pth), as in RQ2 (ac_fe<N>.pth), allows later analysis over training.
# Sampling: every cell samples the instance in batches of 20 episodes until B environment steps, B being the
# instance's budget in RQ2 (rq2_sampling.sh), with the training seed as sampling seed. A is sampled again,
# since the RQ2 samplings did not count actions.
#
# Needs the run folders of rq2.sh with final_model.pth, and the RQ2 datasets (experiments/datasets.sh rq2).
# A rerun skips finished seeds and samplings.
# Results, in GNN-MT/models/rl/<case>/: rq4unmasked-<case>-<instance>/<seed>-<ts>/ (D and C), and in these and
# the rq2matched-<case>-<instance> folders sampling_curve/rq4-masking-{on,off}/.
# Analysis: evaluation/scripts/rq4_masking.py, see experiments/README.md.
cd "$(dirname "$0")/.." || exit 1
set -e
CASES=("$@")
(( ${#CASES[@]} )) || CASES=(cra sp slb)

RUNS=10
STEPS=1000000
CHECKPOINT_STEPS=100000
NAME=rq4unmasked
if [[ -n $SMOKE ]]; then RUNS=1; STEPS=10000; CHECKPOINT_STEPS=5000; NAME=rq4smoke; fi

# As in rq2.sh, except for masking.
HP="hidden_dim=128 graph_encoder=gatv2 encoder_heads=8 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn reward_scale=pooled es_patience=0 masking=False"
R=GNN-MT/models/rl

# The RQ2 runs of SP and SLB used encoder_attr_aggregates=True (see their run_args.json; rq2.sh lacks it), CRA's did not.
# Per case: the reward setting of rq2.sh, and "<instance> <sampling budget B>" of the smallest and largest.
setup() {
  case $1 in
    cra) REWARD="reward_objectives=Cohesion,Coupling reward_weights=0.5,0.5"
      INSTANCES=("CRA_18 100000" "CRA_160 100000") ;;
    sp) REWARD="reward_objectives=CustomerImportanceDev,SprintEffortDev reward_weights=0.5,0.5 reward_constraint_weight=0 encoder_attr_aggregates=True"
      INSTANCES=("sprint-planning-model-4-stakeholders-42-items 90000" "sprint-planning-model-6-stakeholders-124-items 100000") ;;
    slb) REWARD="reward_objectives=StandardDeviation encoder_attr_aggregates=True"
      INSTANCES=("model_ten_stacks 100000" "model_hundred_stacks 100000") ;;
    *) echo "unknown case '$1' (cra, sp or slb)" >&2; exit 1 ;;
  esac
}

# Everything that must exist, checked before the first run.
for c in "${CASES[@]}"; do
  setup "$c"
  for entry in "${INSTANCES[@]}"; do
    read -r instance _ <<< "$entry"
    [[ -d models/generated/$c/rq2/$instance/train-1000 ]] || {
      echo "Missing models/generated/$c/rq2/$instance/train-1000; run experiments/datasets.sh rq2" >&2; exit 1; }
    [[ -n $SMOKE ]] && continue
    found=$(compgen -G "$R/$c/rq2matched-$c-$instance/*/final_model.pth" | wc -l) || true
    [[ $found -eq $RUNS ]] || {
      echo "$R/$c/rq2matched-$c-$instance has $found of $RUNS seeds with final_model.pth; run experiments/rq2.sh" >&2; exit 1; }
  done
done

for c in "${CASES[@]}"; do
  setup "$c"
  for entry in "${INSTANCES[@]}"; do
    read -r instance budget <<< "$entry"
    [[ -n $SMOKE ]] && budget=2000
    ./train_agent.sh --case "$c" --runs "$RUNS" --steps "$STEPS" --checkpoint-steps "$CHECKPOINT_STEPS" --n-envs 20 --env-assignment cycle \
      --partial_trajectories --train-path "models/generated/$c/rq2/$instance/train-1000" \
      --experiment-name "$NAME-$c-$instance" --hyperparams "$HP $REWARD"

    policies=("$NAME-$c-$instance")
    [[ -n $SMOKE ]] || policies+=("rq2matched-$c-$instance")
    for policy in "${policies[@]}"; do
      for masking in on off; do
        ./run_policy.sh --case "$c" --mode batches --n-envs 20 --steps "$budget" --masking "$masking" --label rq4 \
          --policy-dir "$policy" --checkpoint-name final_model.pth --models "models/benchmark/$c/$instance.xmi"
      done
    done
  done
done
