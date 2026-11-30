#!/bin/bash
# RQ2: search on single instances. Every env starts from and resets to the same benchmark instance;
# each run spends that instance's FE budget, the FEs NSGA-II needs to converge there.
# Usage: experiments/rq2.sh <cra|slb|sp> [RUNS] [MODE]
#   RUNS  seeds per instance (default 5): the first RUNS of the seeds in train_agent.sh. Seeds that
#         already completed are skipped, so a later run with 10 only adds seeds 6-10.
#   MODE  how the budget is spent (default scratch):
#         scratch   train a freshly initialized agent           -> rq2-<case>-<instance>
#         finetune  train the pretrained policy further         -> rq2ft-<case>-<instance>
#         sample    sample the pretrained policy, no updates    -> rq2smp-<case>-<instance>
# Example: for c in slb cra sp; do for m in scratch finetune sample; do experiments/rq2.sh $c 5 $m; done; done
#
# Pretrained policy (finetune, sample): seed i uses best_model.pth of seed i of RQ1a
# (rq1a-<case>-n20-p5-<encoder>-rnn, best by validation return), so RUNS is at most its 10 seeds.
# Fine-tuning loads only the weights: the optimizer and the reward normalizer start fresh.
#
# Results, each the archive of all non-dominated states visited, with the FE count:
#   scratch, finetune: after every rollout, in
#     server-executables/output/nn_logs/<case>/<experiment>/<seed>-<ts>/running-solutions.txt.
#     Training stops after the first rollout that reaches the budget, so cut the archive at the budget.
#     No early stopping (es_patience=0), no validation and no final evaluation, which would cost FEs
#     beyond the budget.
#   sample: after every batch of one episode per env, in
#     GNN-MT/models/rl/<case>/rq1a-.../<seed>-<ts>/sampling_curve/rq2smp-<case>-<instance>/<instance>/nn-solutions.txt.
#     Sampling stops after the first batch that reaches the budget.
c=${1:?usage: $0 <cra|slb|sp> [RUNS] [scratch|finetune|sample]}
RUNS=${2:-5}
MODE=${3:-scratch}
cd "$(dirname "$0")/.." || exit 1
set -e

case $c in
  cra) ENC=gatv2 ;;
  slb) ENC=sage ;;
  sp) ENC=gatv2 ;;
  *) echo "unknown case '$c'" >&2; exit 1 ;;
esac
case $MODE in
  scratch|finetune|sample) ;;
  *) echo "unknown mode '$MODE'" >&2; exit 1 ;;
esac

# Chosen in rq2_tuning.sh.
EPOCHS="n_updates_per_iteration=4 target_kl=0"
NORM="normalize_rewards=True"

# The architecture must match the pretrained RQ1a policy (hidden_dim, value head, time feature, encoder).
HP="hidden_dim=64 n_steps=100 mini_batch_size=256 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian time_feature=False \
node_decoder=rnn graph_encoder=$ENC $EPOCHS $NORM \
es_patience=0"

# The first 10 seeds of train_agent.sh, those of RQ1a.
SEEDS=(42 17 92 5 88 101 7 66 23 55)
PRETRAINED="$PWD/GNN-MT/models/rl/$c/rq1a-$c-n20-p5-$ENC-rnn"
if [[ $MODE != scratch && $RUNS -gt ${#SEEDS[@]} ]]; then
  echo "RQ1a has ${#SEEDS[@]} pretrained seeds; RUNS=$RUNS is too many for $MODE" >&2
  exit 1
fi

# best_model.pth of the RQ1a run with seed $1.
pretrained() {
  local found=("$PRETRAINED/$1"-*/best_model.pth)
  if [[ ${#found[@]} -ne 1 || ! -f ${found[0]} ]]; then
    echo "Need exactly one pretrained $PRETRAINED/$1-*/best_model.pth" >&2
    exit 1
  fi
  echo "${found[0]}"
}

for m in models/benchmark/"$c"/*.xmi; do
  instance=$(basename "$m" .xmi)
  # FE budget per instance: the FEs NSGA-II needs to converge on it.
  case $instance in
    model_ten_stacks) FES= ;;
    model_twentyfive_stacks) FES= ;;
    model_fifty_stacks) FES= ;;
    model_hundred_stacks) FES= ;;
    CRA_18) FES= ;;
    CRA_35) FES= ;;
    CRA_80) FES= ;;
    CRA_160) FES= ;;
    sprint-planning-model-4-stakeholders-42-items) FES= ;;
    sprint-planning-model-5-stakeholders-64-items) FES= ;;
    sprint-planning-model-5-stakeholders-119-items) FES= ;;
    sprint-planning-model-6-stakeholders-124-items) FES= ;;
  esac
  if [[ -z "$FES" ]]; then
    echo "No FE budget for $instance; set it in $0" >&2
    exit 1
  fi
  ARGS=(--case "$c" --fes "$FES" --n-envs 20 --partial_trajectories --train-path "$m" --hyperparams "$HP")

  if [[ $MODE == scratch ]]; then
    ./train_agent.sh "${ARGS[@]}" --runs "$RUNS" --experiment-name "rq2-$c-$instance"
  fi

  if [[ $MODE == finetune ]]; then
    for ((i = 1; i <= RUNS; i++)); do
      checkpoint=$(pretrained "${SEEDS[i - 1]}")  # On its own line, so a missing one stops the script.
      ./train_agent.sh "${ARGS[@]}" --run "$i" --experiment-name "rq2ft-$c-$instance" --ac-model "$checkpoint"
    done
  fi

  if [[ $MODE == sample ]]; then
    label="rq2smp-$c-$instance"
    for ((i = 1; i <= RUNS; i++)); do
      checkpoint=$(pretrained "${SEEDS[i - 1]}")
      if [[ -f "$(dirname "$checkpoint")/sampling_curve/$label/runtimes.json" ]]; then
        echo "=== $label seed ${SEEDS[i - 1]}: already complete, skipping ==="
        continue
      fi
      # Runs execute one at a time; run_policy.sh would otherwise connect to another run's server.
      if nc -z localhost 8000 2>/dev/null; then
        echo "port 8000 is in use, so another run seems active" >&2
        exit 1
      fi
      ./run_policy.sh --case "$c" --mode batches --checkpoint "$checkpoint" --models "$m" \
        --n-envs 20 --fes "$FES" --label "$label"
    done
  fi
done
