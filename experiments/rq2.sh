#!/bin/bash
# RQ2: matched policies. One policy per benchmark instance, trained for 1M FEs on 1,000 generated models
# within 5% of the instance's size and properties, 10 seeds each, with a checkpoint every 100k FEs.
# Usage: experiments/rq2.sh
# Needs the RQ2 datasets, generated once beforehand: experiments/datasets.sh rq2.
# Sampling on the benchmark instances afterwards: experiments/rq2_sampling.sh.
#
# Settings of the RQ2 pilot (rq2_pilot.sh): GATv2 with 8 heads of 16 (hidden_dim=128), the 20 envs cycle
# through the 1,000 models, one reward scale per objective for all models, no validation, no early
# stopping, no test set. A rerun skips the seeds that finished (runtimes.json).
# About 95 h on the pilot machine (8-core Xeon, L4); per seed 27-41 min for SLB, 29-108 min for CRA and
# 38-66 min for SP.
# Results: GNN-MT/models/rl/<case>/rq2matched-<case>-<instance>/<seed>-<ts>/ with ac_fe100000.pth ...
# ac_fe1000000.pth, final_model.pth, train_log.jsonl and runtimes.json; logs in server-executables/logs/.
cd "$(dirname "$0")/.." || exit 1

ARGS=(--runs 10 --fes 1000000 --checkpoint-fes 100000 --n-envs 20 --env-assignment cycle --partial_trajectories)
HP="hidden_dim=128 graph_encoder=gatv2 encoder_heads=8 n_steps=100 mini_batch_size=256 n_updates_per_iteration=4 lr=3e-4 clip=0.2 entropy_coef=0.01 \
gamma=0.99 gae_lambda=0.95 value_head=gaussian normalize_rewards=True time_feature=False target_kl=0 \
node_decoder=rnn reward_scale=pooled es_patience=0"
CRA="$HP reward_objectives=Cohesion,Coupling reward_weights=0.5,0.5"
SP="$HP reward_objectives=CustomerImportanceDev,SprintEffortDev reward_weights=0.5,0.5 reward_constraint_weight=0"
SLB="$HP reward_objectives=StandardDeviation"
D=models/generated
R=GNN-MT/models/rl

# The pilot trained run 1 (seed 42) on the three largest instances with exactly these settings and
# datasets. Copied into the experiments, so train_agent.sh skips it (an error here only means no pilot run).
mkdir -p $R/cra/rq2matched-cra-CRA_160 $R/sp/rq2matched-sp-sprint-planning-model-6-stakeholders-124-items \
  $R/slb/rq2matched-slb-model_hundred_stacks
cp -r $R/cra/rq2pilot-cra-CRA_160/42-* $R/cra/rq2matched-cra-CRA_160/
cp -r $R/sp/rq2pilot-sp-sprint-planning-model-6-stakeholders-124-items/42-* \
  $R/sp/rq2matched-sp-sprint-planning-model-6-stakeholders-124-items/
cp -r $R/slb/rq2pilot-slb-model_hundred_stacks/42-* $R/slb/rq2matched-slb-model_hundred_stacks/

./train_agent.sh "${ARGS[@]}" --case cra --train-path $D/cra/rq2/CRA_18/train-1000 \
  --experiment-name rq2matched-cra-CRA_18 --hyperparams "$CRA"
./train_agent.sh "${ARGS[@]}" --case cra --train-path $D/cra/rq2/CRA_35/train-1000 \
  --experiment-name rq2matched-cra-CRA_35 --hyperparams "$CRA"
./train_agent.sh "${ARGS[@]}" --case cra --train-path $D/cra/rq2/CRA_80/train-1000 \
  --experiment-name rq2matched-cra-CRA_80 --hyperparams "$CRA"
./train_agent.sh "${ARGS[@]}" --case cra --train-path $D/cra/rq2/CRA_160/train-1000 \
  --experiment-name rq2matched-cra-CRA_160 --hyperparams "$CRA"

./train_agent.sh "${ARGS[@]}" --case sp --train-path $D/sp/rq2/sprint-planning-model-4-stakeholders-42-items/train-1000 \
  --experiment-name rq2matched-sp-sprint-planning-model-4-stakeholders-42-items --hyperparams "$SP"
./train_agent.sh "${ARGS[@]}" --case sp --train-path $D/sp/rq2/sprint-planning-model-5-stakeholders-64-items/train-1000 \
  --experiment-name rq2matched-sp-sprint-planning-model-5-stakeholders-64-items --hyperparams "$SP"
./train_agent.sh "${ARGS[@]}" --case sp --train-path $D/sp/rq2/sprint-planning-model-5-stakeholders-95-items/train-1000 \
  --experiment-name rq2matched-sp-sprint-planning-model-5-stakeholders-95-items --hyperparams "$SP"
./train_agent.sh "${ARGS[@]}" --case sp --train-path $D/sp/rq2/sprint-planning-model-6-stakeholders-124-items/train-1000 \
  --experiment-name rq2matched-sp-sprint-planning-model-6-stakeholders-124-items --hyperparams "$SP"

./train_agent.sh "${ARGS[@]}" --case slb --train-path $D/slb/rq2/model_ten_stacks/train-1000 \
  --experiment-name rq2matched-slb-model_ten_stacks --hyperparams "$SLB"
./train_agent.sh "${ARGS[@]}" --case slb --train-path $D/slb/rq2/model_twentyfive_stacks/train-1000 \
  --experiment-name rq2matched-slb-model_twentyfive_stacks --hyperparams "$SLB"
./train_agent.sh "${ARGS[@]}" --case slb --train-path $D/slb/rq2/model_fifty_stacks/train-1000 \
  --experiment-name rq2matched-slb-model_fifty_stacks --hyperparams "$SLB"
./train_agent.sh "${ARGS[@]}" --case slb --train-path $D/slb/rq2/model_hundred_stacks/train-1000 \
  --experiment-name rq2matched-slb-model_hundred_stacks --hyperparams "$SLB"
