#!/bin/bash
# RQ2 sampling: every seed of experiments/rq2.sh samples its benchmark instance with each checkpoint in
# CHECKPOINTS, in batches of one episode per env (20 envs), until the instance's EA budget B
# (experiments/ea/instances.csv), once, with its training seed as sampling seed.
# Usage: experiments/rq2_sampling.sh
# CHECKPOINTS holds the training FEs of the ac_fe<FE>.pth to sample: 1M first, the policy RQ2 reports
# (identical to final_model.pth), then the others for break-even over the training budget T. Shorten
# it to sample fewer. A rerun skips the seeds whose sampling finished (runtimes.json). About 2 min per
# seed and checkpoint, so about 4 h per checkpoint for the 120 seeds.
# Results: <run>/sampling_curve/rq2/fe<FE>/<instance>/nn-solutions.txt (per batch the cumulative FEs,
# then the archive so far) and <run>/sampling_curve/rq2/fe<FE>/runtimes.json, in the run folders of rq2.sh.
cd "$(dirname "$0")/.." || exit 1

CHECKPOINTS=(1000000 100000 200000 300000 400000 500000 600000 700000 800000 900000)
ARGS=(--mode batches --n-envs 20)
B=models/benchmark

for fe in "${CHECKPOINTS[@]}"; do
  A=("${ARGS[@]}" --checkpoint-name "ac_fe$fe.pth" --label "rq2/fe$fe")
  ./run_policy.sh "${A[@]}" --case cra --policy-dir rq2matched-cra-CRA_18 --models $B/cra/CRA_18.xmi --fes 60000
  ./run_policy.sh "${A[@]}" --case cra --policy-dir rq2matched-cra-CRA_35 --models $B/cra/CRA_35.xmi --fes 90000
  ./run_policy.sh "${A[@]}" --case cra --policy-dir rq2matched-cra-CRA_80 --models $B/cra/CRA_80.xmi --fes 100000
  ./run_policy.sh "${A[@]}" --case cra --policy-dir rq2matched-cra-CRA_160 --models $B/cra/CRA_160.xmi --fes 100000

  ./run_policy.sh "${A[@]}" --case sp --policy-dir rq2matched-sp-sprint-planning-model-4-stakeholders-42-items \
    --models $B/sp/sprint-planning-model-4-stakeholders-42-items.xmi --fes 90000
  ./run_policy.sh "${A[@]}" --case sp --policy-dir rq2matched-sp-sprint-planning-model-5-stakeholders-64-items \
    --models $B/sp/sprint-planning-model-5-stakeholders-64-items.xmi --fes 100000
  ./run_policy.sh "${A[@]}" --case sp --policy-dir rq2matched-sp-sprint-planning-model-5-stakeholders-95-items \
    --models $B/sp/sprint-planning-model-5-stakeholders-95-items.xmi --fes 100000
  ./run_policy.sh "${A[@]}" --case sp --policy-dir rq2matched-sp-sprint-planning-model-6-stakeholders-124-items \
    --models $B/sp/sprint-planning-model-6-stakeholders-124-items.xmi --fes 100000

  ./run_policy.sh "${A[@]}" --case slb --policy-dir rq2matched-slb-model_ten_stacks --models $B/slb/model_ten_stacks.xmi --fes 50000
  ./run_policy.sh "${A[@]}" --case slb --policy-dir rq2matched-slb-model_twentyfive_stacks --models $B/slb/model_twentyfive_stacks.xmi --fes 70000
  ./run_policy.sh "${A[@]}" --case slb --policy-dir rq2matched-slb-model_fifty_stacks --models $B/slb/model_fifty_stacks.xmi --fes 90000
  ./run_policy.sh "${A[@]}" --case slb --policy-dir rq2matched-slb-model_hundred_stacks --models $B/slb/model_hundred_stacks.xmi --fes 100000
done
