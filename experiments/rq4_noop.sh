#!/bin/bash
# RQ4 follow-up: why do policies trained without masks do better on CRA_160? A failed action leaves the model
# unchanged at no cost, an option that masks remove. Here the policies keep all masks and get this option as a
# rule of its own, doNothing: it costs a step, earns 0 and is no FE (masking=noop).
# HV near rq4unmasked (cell C): the option explains the difference; near rq2matched (cell A): it does not.
#
# Usage: experiments/rq4_noop.sh [SEEDS]   (default: the first 3 seeds, about 5.5 h; later 10 adds the others)
#   SMOKE=1 trains one seed for 10k steps as rq4smokenothing-cra-CRA_160; delete that run folder afterwards.
#
# Everything else as in rq4.sh: 1M environment steps, RQ2's settings and dataset. Sampled for 100000 steps twice:
# with all masks and without doNothing, like cells A and C (rq4-masking-on), and as trained, to see at which step of an
# episode the policy does nothing (rq4steps). A rerun skips finished seeds and samplings.
# Results: GNN-MT/models/rl/cra/rq4nothing-cra-CRA_160/<seed>-<ts>/, with sampling_curve/{rq4-masking-on,rq4steps}/.
# Analysis: evaluation/scripts/rq4_noop.py
cd "$(dirname "$0")/.." || exit 1
set -e
RUNS=${1:-3}
STEPS=1000000
CHECKPOINT_STEPS=100000
BUDGET=100000
NAME=rq4nothing-cra-CRA_160
if [[ -n $SMOKE ]]; then RUNS=1; STEPS=10000; CHECKPOINT_STEPS=5000; BUDGET=2000; NAME=rq4smokenothing-cra-CRA_160; fi

# As in rq4.sh, except for masking.
HP="hidden_dim=128 graph_encoder=gatv2 encoder_heads=8 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn reward_scale=pooled es_patience=0 masking=noop"
REWARD="reward_objectives=Cohesion,Coupling reward_weights=0.5,0.5"
DATA=models/generated/cra/rq2/CRA_160/train-1000
[[ -d $DATA ]] || { echo "Missing $DATA; run experiments/datasets.sh rq2" >&2; exit 1; }

./train_agent.sh --case cra --runs "$RUNS" --steps "$STEPS" --checkpoint-steps "$CHECKPOINT_STEPS" --n-envs 20 --env-assignment cycle \
  --partial_trajectories --train-path "$DATA" --experiment-name "$NAME" --hyperparams "$HP $REWARD"

for sampling in "--masking on --label rq4" "--label rq4steps"; do
  # shellcheck disable=SC2086
  ./run_policy.sh --case cra --mode batches --n-envs 20 --steps "$BUDGET" $sampling \
    --policy-dir "$NAME" --checkpoint-name final_model.pth --models models/benchmark/cra/CRA_160.xmi
done
