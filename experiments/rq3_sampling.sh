#!/bin/bash
# RQ3 sampling: every seed of experiments/rq2.sh, trained on one benchmark instance, samples each of the
# other three benchmark instances of its case with its final policy (ac_fe1000000.pth, identical to
# final_model.pth), in batches of one episode per env (20 envs), until a fixed budget of 100k FEs, once,
# with its training seed as sampling seed.
# Usage: experiments/rq3_sampling.sh
# A rerun skips the seeds whose sampling of a target finished (runtimes.json).
# Results: <run>/sampling_curve/rq3/<target>/<target>/nn-solutions.txt (per batch the cumulative FEs,
# then the archive so far) and <run>/sampling_curve/rq3/<target>/runtimes.json, in the run folders of rq2.sh.
cd "$(dirname "$0")/.." || exit 1

ARGS=(--mode batches --n-envs 20 --checkpoint-name ac_fe1000000.pth --fes 100000)
B=models/benchmark

sample_others() {
  local c=$1; shift
  local src tgt
  for src in "$@"; do
    for tgt in "$@"; do
      [[ "$tgt" == "$src" ]] && continue
      ./run_policy.sh "${ARGS[@]}" --case "$c" --policy-dir "rq2matched-$c-$src" \
        --models "$B/$c/$tgt.xmi" --label "rq3/$tgt"
    done
  done
}

sample_others cra CRA_18 CRA_35 CRA_80 CRA_160
sample_others sp sprint-planning-model-4-stakeholders-42-items sprint-planning-model-5-stakeholders-64-items \
  sprint-planning-model-5-stakeholders-95-items sprint-planning-model-6-stakeholders-124-items
sample_others slb model_ten_stacks model_twentyfive_stacks model_fifty_stacks model_hundred_stacks
